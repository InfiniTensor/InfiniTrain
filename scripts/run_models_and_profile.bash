#!/bin/bash

# Parse the entire run up front so edits during execution cannot shift Bash's read position.
{
set -e
set -o pipefail

usage() {
    cat <<'EOF'
Usage: run_models_and_profile.bash [--test-config path] [--only-run tag1,tag2]

Options:
  --test-config PATH  Path to test config JSON. Default: test_config.json.
  --only-run TAGS   Only run the specified tag groups, separated by commas.
  -h, --help        Show this help message.

Configuration:
  MAX_TEST_ATTEMPTS  Maximum attempts for model tests and CTest retries. Set it in the environment or test config. Default: 2.
EOF
}

CONFIG_FILE="test_config.json"
ONLY_RUN_TAGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --test-config)
            [[ $# -lt 2 ]] && { echo "Error: --test-config requires a file path."; exit 1; }
            CONFIG_FILE="$2"
            shift 2
            ;;
        --test-config=*)
            CONFIG_FILE="${1#*=}"
            shift
            ;;
        --only-run)
            [[ $# -lt 2 ]] && { echo "Error: --only-run requires a comma-separated tag list."; exit 1; }
            ONLY_RUN_TAGS="$2"
            shift 2
            ;;
        --only-run=*)
            ONLY_RUN_TAGS="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Error: Unknown option: $1"
            usage
            exit 1
            ;;
        *)
            echo "Error: Unknown positional argument: $1"
            usage
            exit 1
            ;;
    esac
done

# Dependencies check
if ! command -v jq >/dev/null 2>&1; then
    echo "Error: jq is required. Install with: sudo apt-get install -y jq"
    exit 1
fi

# Read variables
read_var() {
    local key="$1"
    jq -r --arg k "$key" '.variables[$k] // empty' "$CONFIG_FILE"
}

# GNU sed supports -u; BSD/macOS sed does not. Buffering is acceptable there
# because callers wait for the filter process to exit before reading logs.
if sed --help 2>&1 | grep -q -- --unbuffered; then
    REDACT_SED_BUFFER=(-u)
else
    REDACT_SED_BUFFER=()
fi

# Redact the current $HOME prefix exactly, then fall back to generic account
# directories for other users. Usernames are limited to POSIX-safe characters
# so delimiters such as ':' or ',' do not get consumed as part of the name.
REDACT_HOME_RULE=""
if [[ -n "$HOME" && "$HOME" != "/" ]]; then
    REDACT_HOME_RULE="s@$(printf '%s' "$HOME" | sed 's/[][\\.*^$(){}?+|@]/\\&/g')@<home>@g; "
fi

redact_log_paths() {
    sed -E "${REDACT_SED_BUFFER[@]}" \
        "${REDACT_HOME_RULE}s@/(home|Users)/[[:alnum:]_.-]+@<home>@g; s@~/@<home>/@g; s@/root([^[:alnum:]_-])@<home>\\1@g; s@/root\$@<home>@g" "$@"
}

BUILD_DIR="$(read_var BUILD_DIR)";              : "${BUILD_DIR:=../build}"
LOG_DIR="$(read_var LOG_DIR)";                  : "${LOG_DIR:=logs}"
PROFILE_LOG_DIR="$(read_var PROFILE_LOG_DIR)";  : "${PROFILE_LOG_DIR:=./profile_logs}"
COMPARE_LOG_DIR="$(read_var COMPARE_LOG_DIR)";  : "${COMPARE_LOG_DIR:=}"
RUN_CTEST="$(read_var RUN_CTEST)";              : "${RUN_CTEST:=true}"
RUN_PROFILE_TEST="$(read_var RUN_PROFILE_TEST)";  : "${RUN_PROFILE_TEST:=true}"
CKPT_ROOT_DIR="$(read_var CKPT_ROOT_DIR)";      : "${CKPT_ROOT_DIR:=/data1/ckpt}"
MIXTRAL_INPUT_BIN="$(read_var MIXTRAL_INPUT_BIN)";       : "${MIXTRAL_INPUT_BIN:=/data/shared/InfiniTrain-dev/data/llmc/llama3/tinyshakespeare/tiny_shakespeare_train.bin}"
MIXTRAL_LLMC_FILEPATH="$(read_var MIXTRAL_LLMC_FILEPATH)"; : "${MIXTRAL_LLMC_FILEPATH:=/data/shared/InfiniTrain-dev/data/llmc/mixtral/mixtral_megatron_export.bin}"
GPT2_TEST_GROUPS="$(read_var GPT2_TEST_GROUPS)";          : "${GPT2_TEST_GROUPS:=basic,zero,lora,checkpoint}"
LLAMA3_TEST_GROUPS="$(read_var LLAMA3_TEST_GROUPS)";      : "${LLAMA3_TEST_GROUPS:=basic,zero,lora,checkpoint}"
QWEN3_TEST_GROUPS="$(read_var QWEN3_TEST_GROUPS)";        : "${QWEN3_TEST_GROUPS:=qwen3}"
MIXTRAL_TEST_GROUPS="$(read_var MIXTRAL_TEST_GROUPS)";    : "${MIXTRAL_TEST_GROUPS:=moe}"
DEVICE_BACKEND="$(read_var DEVICE_BACKEND)";             : "${DEVICE_BACKEND:=cuda}"
MAX_TEST_ATTEMPTS="${MAX_TEST_ATTEMPTS:-$(read_var MAX_TEST_ATTEMPTS)}"; : "${MAX_TEST_ATTEMPTS:=2}"

# export custom variables from config first. LOG_DIR/PROFILE_LOG_DIR are normalized below.
while IFS="=" read -r k v; do
    [[ -z "$k" || "$k" == "null" ]] && continue
    # MAX_TEST_ATTEMPTS was already resolved with environment taking precedence.
    [[ "$k" == "MAX_TEST_ATTEMPTS" ]] && continue
    export "$k"="$v"
done < <(jq -r '.variables | to_entries[] | "\(.key)=\(.value)"' "$CONFIG_FILE")

export MAX_TEST_ATTEMPTS

if [[ ! "$MAX_TEST_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: MAX_TEST_ATTEMPTS must be a positive integer, got '${MAX_TEST_ATTEMPTS}'." >&2
    exit 1
fi

# Global variable to save the last cmake command
LAST_CMAKE_CMD=""
declare -A SELECTED_TAGS=()
TOTAL_TESTS=0
FAILED_TEST_CASES=()
FAILED_TEST_LOGS=()
PASSED_ON_RETRY_TEST_CASES=()
PASSED_ON_RETRY_TEST_LOGS=()

RUN_STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
RUN_ID="$(date '+%Y%m%d_%H%M%S')"
RUN_DATE="$(date '+%Y%m%d')"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
: "${GIT_BRANCH:=unknown}"
GIT_COMMIT_FULL="$(git rev-parse HEAD 2>/dev/null || true)"
: "${GIT_COMMIT_FULL:=unknown}"
GIT_COMMIT_SHORT="${GIT_COMMIT_FULL:0:7}"
SAFE_GIT_BRANCH="${GIT_BRANCH//\//_}"
SAFE_GIT_BRANCH="${SAFE_GIT_BRANCH//[[:space:]]/_}"
SAFE_GIT_BRANCH="$(printf '%s' "$SAFE_GIT_BRANCH" | tr -cd '[:alnum:]_.-')"
: "${SAFE_GIT_BRANCH:=unknown}"

LOG_DIR_PARENT="$(dirname "$LOG_DIR")"
if [[ "$LOG_DIR_PARENT" == "." ]]; then
    RUN_OUTPUT_DIR="${RUN_DATE}/${SAFE_GIT_BRANCH}_${GIT_COMMIT_SHORT}"
else
    RUN_OUTPUT_DIR="${LOG_DIR_PARENT}/${RUN_DATE}/${SAFE_GIT_BRANCH}_${GIT_COMMIT_SHORT}"
fi
LOG_DIR="${RUN_OUTPUT_DIR}/logs"
PROFILE_LOG_DIR="${RUN_OUTPUT_DIR}/profile_logs"

mkdir -p "$BUILD_DIR" "$LOG_DIR" "$PROFILE_LOG_DIR"
export BUILD_DIR LOG_DIR PROFILE_LOG_DIR

RUN_METADATA_FILE="${LOG_DIR}/run_metadata.log"
: > "$RUN_METADATA_FILE"
RUN_METADATA_FILE="$(realpath "$RUN_METADATA_FILE")"
{
    echo "[RUN_STARTED_AT] $RUN_STARTED_AT"
    echo "[RUN_ID] $RUN_ID"
    echo "[GIT_BRANCH] $GIT_BRANCH"
    echo "[GIT_COMMIT] $GIT_COMMIT_FULL"
    echo "[GIT_COMMIT_SHORT] $GIT_COMMIT_SHORT"
    echo "[CONFIG_FILE] $(basename -- "$CONFIG_FILE")"
    echo "[LOG_DIR] logs"
    echo "[PROFILE_LOG_DIR] profile_logs"
} > "$RUN_METADATA_FILE"
echo -e "\033[1;33mRun metadata:\033[0m $RUN_METADATA_FILE" | redact_log_paths
echo -e "\033[1;33mRun log dir:\033[0m $LOG_DIR" | redact_log_paths
echo -e "\033[1;33mRun profile log dir:\033[0m $PROFILE_LOG_DIR" | redact_log_paths

normalize_tag() {
    local raw="$1"
    raw="${raw#"${raw%%[![:space:]]*}"}"
    raw="${raw%"${raw##*[![:space:]]}"}"
    printf '%s' "$raw"
}

cmake_bool_value() {
    if [[ "$1" == "true" ]]; then
        printf 'ON'
    else
        printf 'OFF'
    fi
}

set_cmake_option() {
    local cmd="$1"
    local option="$2"
    local value="$3"
    local flag="-D${option}=${value}"

    if [[ "$cmd" =~ (^|[[:space:]])-D${option}= ]]; then
        cmd="$(printf '%s' "$cmd" | sed -E "s#(^|[[:space:]])-D${option}=[^[:space:]]+#\1${flag}#")"
    elif [[ "$cmd" == *" .."* ]]; then
        cmd="${cmd/ ../ ${flag} ..}"
    else
        cmd="${cmd} ${flag}"
    fi

    printf '%s' "$cmd"
}

if [[ -n "$ONLY_RUN_TAGS" ]]; then
    IFS=',' read -r -a requested_tags <<< "$ONLY_RUN_TAGS"
    for raw_tag in "${requested_tags[@]}"; do
        tag="$(normalize_tag "$raw_tag")"
        [[ -z "$tag" ]] && continue
        SELECTED_TAGS["$tag"]=1
    done

    if [[ ${#SELECTED_TAGS[@]} -eq 0 ]]; then
        echo "Error: --only-run did not contain any valid tags."
        exit 1
    fi
fi

# Clean the build directory
clean_build_dir() {
    echo -e "\033[1;31m[CLEAN] Removing all contents in: ${BUILD_DIR}\033[0m" | redact_log_paths
    mkdir -p "$BUILD_DIR"
    rm -rf "${BUILD_DIR:?}/"*
}

# Clean checkpoint directories (called once at start of script)
clean_checkpoints() {
    if [[ -d "$CKPT_ROOT_DIR" ]]; then
        echo -e "\033[1;31m[CLEAN] Removing: ${CKPT_ROOT_DIR}\033[0m" | redact_log_paths
        rm -rf "${CKPT_ROOT_DIR:?}"
    fi
}

record_test_result() {
    local result="$1"
    local test_case="$2"
    local log_path="$3"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    case "$result" in
        pass)
            ;;
        pass-on-retry)
            PASSED_ON_RETRY_TEST_CASES+=("$test_case")
            PASSED_ON_RETRY_TEST_LOGS+=("$log_path")
            ;;
        fail)
            FAILED_TEST_CASES+=("$test_case")
            FAILED_TEST_LOGS+=("$log_path")
            ;;
        *)
            echo "Error: Unknown test result '${result}' for ${test_case}." >&2
            return 1
            ;;
    esac
}

emit_ctest_results() {
    local output_file="$1"

    awk '
    function is_test_status_line() {
        return $0 ~ /^[[:space:]]*([0-9]+\/[0-9]+[[:space:]]+)?Test[[:space:]]+#[0-9]+:/
    }

    is_test_status_line() && (/Passed/ || /\*\*\*/) {
        for (i = 1; i <= NF; i++) {
            if ($i == "Test") {
                test_number = $(i + 1)
                break
            }
        }
        sub(/^#/, "", test_number)
        sub(/:$/, "", test_number)

        test_name = $0
        sub(/^[[:space:]]*([0-9]+\/[0-9]+[[:space:]]+)?Test[[:space:]]+#[0-9]+:[[:space:]]*/, "", test_name)
        sub(/[[:space:]]+[.]+[[:space:]]*(Passed|\*\*\*[^[:space:]]*).*/, "", test_name)
        failed = $0 ~ /\*\*\*/ && $0 !~ /\*\*\*Skipped/

        if (!(test_number in seen_tests)) {
            seen_tests[test_number] = 1
            test_order[++test_count] = test_number
        }
        test_names[test_number] = test_name
        if (failed) {
            saw_failure[test_number] = 1
        }
        final_results[test_number] = failed ? "fail" : "pass"
    }

    END {
        for (i = 1; i <= test_count; i++) {
            test_number = test_order[i]
            if (final_results[test_number] == "fail") {
                result = "fail"
            } else if (saw_failure[test_number]) {
                result = "pass-on-retry"
            } else {
                result = "pass"
            }
            printf "[CTEST_RESULT]\t%s\t%s/%s\n", result, ENVIRON["LOG_NAME"], test_names[test_number]
        }
    }
    ' "$output_file"
}

clean_retry_checkpoint_dir() {
    local cmd="$1"
    local save_dir=""

    if [[ "$cmd" =~ [[:space:]]--save=([^[:space:]]+) ]]; then
        save_dir="${BASH_REMATCH[1]}"
    fi
    if [[ -z "$save_dir" ]]; then
        return
    fi

    local ckpt_root_dir save_realpath
    ckpt_root_dir="$(realpath -m "$CKPT_ROOT_DIR")"
    save_realpath="$(realpath -m "$save_dir")"
    if [[ "$save_realpath" == "$ckpt_root_dir"/* ]]; then
        rm -rf -- "${save_realpath:?}"
        echo "[RETRY CLEAN] Removed checkpoint save directory: ${save_realpath}"
    fi
}

print_test_summary() {
    local failed="${#FAILED_TEST_CASES[@]}"
    local passed_on_retry="${#PASSED_ON_RETRY_TEST_CASES[@]}"
    local passed=$((TOTAL_TESTS - failed - passed_on_retry))
    local color='\033[1;32m'
    if ((failed > 0)); then
        color='\033[1;31m'
    fi

    printf '\n%b' "$color"
    {
        echo "============================================================"
        printf '[SUMMARY] Failed / Total test cases: %d / %d\n' "$failed" "$TOTAL_TESTS"
        printf '[SUMMARY] Pass / Pass on retry / Fail: %d / %d / %d\n' "$passed" "$passed_on_retry" "$failed"
        printf '[SUMMARY] Passed on retry: %d\n' "$passed_on_retry"
        local idx
        for ((idx=0; idx<failed; idx++)); do
            printf '[FAILED] %s\n  Log: %s\n' "${FAILED_TEST_CASES[$idx]}" "${FAILED_TEST_LOGS[$idx]}"
        done
        for ((idx=0; idx<passed_on_retry; idx++)); do
            printf '[PASSED ON RETRY] %s\n  Log: %s\n' "${PASSED_ON_RETRY_TEST_CASES[$idx]}" "${PASSED_ON_RETRY_TEST_LOGS[$idx]}"
        done
        echo "============================================================"
    } | tee "${LOG_DIR}/test_summary.log"
    printf '\033[0m'
}

run_ctest() {
    local gpu_list=()
    local cuda_tests=()

    if [[ -n "${CTEST_CUDA_GPUS:-}" ]]; then
        IFS=',' read -r -a gpu_list <<< "$CTEST_CUDA_GPUS"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        mapfile -t gpu_list < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
    fi

    if [[ ${#gpu_list[@]} -eq 0 ]]; then
        gpu_list=(0)
    fi

    local filtered_gpu_list=()
    local gpu
    for gpu in "${gpu_list[@]}"; do
        gpu="${gpu//[[:space:]]/}"
        [[ -z "$gpu" ]] && continue
        filtered_gpu_list+=("$gpu")
    done

    if [[ ${#filtered_gpu_list[@]} -eq 0 ]]; then
        filtered_gpu_list=(0)
    fi

    local failed=0
    local ctest_output_file
    ctest_output_file="$(mktemp "${TMPDIR:-/tmp}/run_models_ctest.XXXXXX")"
    if ! ctest --output-on-failure --repeat until-pass:"$MAX_TEST_ATTEMPTS" -LE cuda -j"$(nproc)" > "$ctest_output_file" 2>&1; then
        failed=1
    fi
    cat "$ctest_output_file"
    LOG_NAME="$log_name" emit_ctest_results "$ctest_output_file"
    rm -f "$ctest_output_file"

    mapfile -t cuda_tests < <(ctest -N -L cuda | sed -n 's/^ *Test *#[0-9][0-9]*: //p')
    if [[ ${#cuda_tests[@]} -eq 0 ]]; then
        return "$failed"
    fi

    local worker_count="${#filtered_gpu_list[@]}"
    local pids=()
    local worker_idx
    for ((worker_idx = 0; worker_idx < worker_count; worker_idx++)); do
        (
            local worker_failed=0
            local test_idx="$worker_idx"
            local test_name
            local ctest_output_file
            local assigned_gpu="${filtered_gpu_list[$worker_idx]}"

            while ((test_idx < ${#cuda_tests[@]})); do
                test_name="${cuda_tests[$test_idx]}"
                echo "[CUDA GPU ${assigned_gpu}] ${test_name}"
                ctest_output_file="$(mktemp "${TMPDIR:-/tmp}/run_models_ctest.XXXXXX")"
                if CUDA_VISIBLE_DEVICES="$assigned_gpu" ctest --output-on-failure --repeat until-pass:"$MAX_TEST_ATTEMPTS" -R "^${test_name}$" -j1 > "$ctest_output_file" 2>&1; then
                    :
                else
                    worker_failed=1
                fi
                cat "$ctest_output_file"
                LOG_NAME="$log_name" emit_ctest_results "$ctest_output_file"
                rm -f "$ctest_output_file"
                test_idx=$((test_idx + worker_count))
            done

            exit "$worker_failed"
        ) &
        pids+=("$!")
    done

    local pid
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done

    return "$failed"
}

# Run a command and log output
run_and_log() {
    local cmd="$1"
    local log_name="$2"
    local is_profile="$3"
    local tag="${4:-basic}"
    local timestamp
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    local tag_log_dir="${LOG_DIR}/${tag}"
    mkdir -p "$tag_log_dir"
    local log_path="$(realpath "${tag_log_dir}/${log_name}.log")"
    echo -e "\033[1;32m============================================================\033[0m"
    echo -e "\033[1;36m[$timestamp] [Running] ${log_name}\033[0m"
    
    # Print the command being executed
    echo -e "\033[1;33mCommand:\033[0m $cmd" | redact_log_paths

    # Print the most recent CMake command
    if [[ -n "$LAST_CMAKE_CMD" ]]; then
        echo -e "\033[1;34mLast CMake Command:\033[0m $LAST_CMAKE_CMD" | redact_log_paths
    fi

    echo -e "\033[1;33mLog file:\033[0m $log_path" | redact_log_paths

    # Notify if profiling mode is enabled
    if [[ "$is_profile" == "yes" ]]; then
        echo -e "\033[1;35m[PROFILE MODE ON] Profiling logs will be saved to: ${PROFILE_LOG_DIR}\033[0m" | redact_log_paths
    fi

    echo -e "\033[1;32m============================================================\033[0m"

    local expanded_cmd="${cmd//\$LORA_WEIGHTS_DIR/$LORA_WEIGHTS_DIR}"
    local max_attempts="$MAX_TEST_ATTEMPTS"
    # Build failures remain fatal; CTest retries individual tests internally.
    if [[ "$tag" == "build" || "$tag" == "ctest" ]]; then
        max_attempts=1
    fi

    local attempt exit_code=0 passed_on_retry=0
    for ((attempt=1; attempt<=max_attempts; attempt++)); do
        if ((attempt > 1)); then
            clean_retry_checkpoint_dir "$expanded_cmd"
        fi

        # Overwrite the previous attempt while preserving metadata for the final log.
        {
            if [[ -n "$LAST_CMAKE_CMD" ]]; then
                echo "[LAST_CMAKE] $LAST_CMAKE_CMD" | redact_log_paths
            fi
            echo "[RUN_METADATA] $RUN_METADATA_FILE" | redact_log_paths
            echo "[RUN_STARTED_AT] $RUN_STARTED_AT"
            echo "[GIT_BRANCH] $GIT_BRANCH"
            echo "[GIT_COMMIT] $GIT_COMMIT_FULL"
            echo "[GIT_COMMIT_SHORT] $GIT_COMMIT_SHORT"
            echo "[COMMAND] $expanded_cmd" | redact_log_paths
        } > "$log_path"
        pushd "$BUILD_DIR" > /dev/null

        # Filter output before writing it, including logs from interrupted commands.
        # A pipeline is compatible with Bash 3.2 (macOS) and waits for the filter
        # to flush before the log is read again. PIPESTATUS preserves the test
        # command's exit code separately from the redaction filter's status.
        local -a pipe_status
        set +e
        eval "$cmd" 2>&1 | redact_log_paths >> "$log_path"
        pipe_status=("${PIPESTATUS[@]}")
        set -e
        exit_code="${pipe_status[0]}"
        if [[ "${pipe_status[1]}" -ne 0 ]]; then
            echo -e "\033[1;31m[ERROR] Log redaction filter failed with status ${pipe_status[1]}\033[0m" | redact_log_paths >&2
            exit_code=1
        fi

        popd > /dev/null
        echo "[EXIT_CODE] $exit_code" >> "$log_path"

        if [[ "$is_profile" == "yes" ]]; then
            move_profile_logs "$log_name" "$tag"
        fi

        if [[ "$exit_code" -eq 0 ]]; then
            if ((attempt > 1)); then
                passed_on_retry=1
            fi
            break
        fi

        echo -e "\033[1;31m============================================================\033[0m"
        echo -e "\033[1;31m[ERROR] Attempt ${attempt}/${max_attempts} failed (exit code ${exit_code}): ${cmd}\033[0m" | redact_log_paths
        echo -e "\033[1;31m[ERROR] See log file for details: ${log_path}\033[0m" | redact_log_paths
        echo -e "\033[1;31m============================================================\033[0m"
        echo ""
        echo "[ERROR] Last 20 lines of log:"
        tail -20 "$log_path"
        if ((attempt < max_attempts)); then
            echo "[RETRY] Retrying ${log_name} once." | tee -a "$log_path"
        fi
    done

    if [[ "$tag" == "ctest" ]]; then
        # Collect parallel worker results from the existing CTest log into parent-shell memory.
        local result_marker result_status result_name saw_test_failure=0
        while IFS=$'\t' read -r result_marker result_status result_name; do
            if [[ "$result_marker" == "[CTEST_RESULT]" ]]; then
                record_test_result "$result_status" "$result_name" "$log_path"
                [[ "$result_status" == "fail" ]] && saw_test_failure=1
            fi
        done < "$log_path"
        if [[ "$exit_code" -ne 0 && "$saw_test_failure" -eq 0 ]]; then
            record_test_result "fail" "${build_id}/${tag}/${log_name}/run" "$log_path"
        fi
    elif [[ "$tag" != "build" ]]; then
        if [[ "$exit_code" -ne 0 ]]; then
            record_test_result "fail" "${build_id}/${tag}/${log_name}" "$log_path"
        elif ((passed_on_retry)); then
            record_test_result "pass-on-retry" "${build_id}/${tag}/${log_name}" "$log_path"
        else
            record_test_result "pass" "${build_id}/${tag}/${log_name}" "$log_path"
        fi
    fi

    if [[ "$exit_code" -ne 0 ]]; then
        if [[ "$tag" == "build" ]]; then
            exit "$exit_code"
        fi
        echo "[FAILED] ${log_name}: continuing to the next test." | tee -a "$log_path"
    fi
}


# Move profiling output logs
move_profile_logs() {
    local prefix="$1"
    local tag="${2:-basic}"
    local tag_profile_dir="${PROFILE_LOG_DIR}/${tag}"
    mkdir -p "$tag_profile_dir"

    # Move *.report.rankN files
    for report_file in "${BUILD_DIR}"/*.report.rank*; do
        if [[ -f "$report_file" ]]; then
            local base_name
            base_name=$(basename "$report_file")
            mv "$report_file" "${tag_profile_dir}/${prefix}_${base_name}"
            echo "Moved $base_name to ${tag_profile_dir}/${prefix}_${base_name}" | redact_log_paths
        fi
    done

    # Move *.records.log.rankN files
    for record_file in "${BUILD_DIR}"/*.records.log.rank*; do
        if [[ -f "$record_file" ]]; then
            local base_name
            base_name=$(basename "$record_file")
            mv "$record_file" "${tag_profile_dir}/${prefix}_${base_name}"
            echo "Moved $base_name to ${tag_profile_dir}/${prefix}_${base_name}" | redact_log_paths
        fi
    done
}

# Build "--key=value" arg string from tests[i].args.
# For checkpoint-related args, automatically isolate by model and run mode
# (resume/no_resume) to avoid cross-test overwrites in one-click runs.
args_string_for_test() {
    local group_idx="$1"
    local test_idx="$2"
    local model_name="$3"
    local test_id="$4"

    jq -r --argjson g "$group_idx" --argjson t "$test_idx" --arg model "$model_name" --arg test_id "$test_id" '
    def namespaced_path($p; $model; $mode):
        if ($p | test("/(?:checkpoint_step_|iter_)[0-9]+($|/)")) then
            ($p | capture("^(?<prefix>.*)/(?:checkpoint_step_|iter_)(?<iteration>[0-9]+)(?<suffix>/.*)?$")) as $m
            | ("0000000" + $m.iteration)[-7:] as $iteration
            | ($m.prefix + "/" + $model + "/" + $mode + "/iter_" + $iteration + ($m.suffix // ""))
        else
            ($p + "/" + $model + "/" + $mode)
        end;

    .test_groups[$g].tests[$t].args as $args
    | (if ($args | has("load")) then "resume" else "no_resume" end) as $run_mode
    | (if (($args.load // "") | test("no_resume")) then "no_resume" else "resume" end) as $resume_src_mode
    | $args
    | (if has("save") then .save = namespaced_path(.save; $model; $run_mode) else . end)
    | (if has("load") then .load = namespaced_path(.load; $model; $resume_src_mode) else . end)
    | to_entries[]
    | "--\(.key)=\(.value|tostring)"
    ' "$CONFIG_FILE" | paste -sd' ' - | \
       sed "s|@CKPT_ROOT_DIR@|${CKPT_ROOT_DIR}|g"
}

group_runs_model() {
    local group_idx="$1"
    local model_name="$2"
    jq -e --argjson g "$group_idx" --arg model "$model_name" '
        .test_groups[$g].models as $models
        | $models == null or ($models | index($model) != null)
    ' "$CONFIG_FILE" >/dev/null
}

tag_enabled_for_model() {
    local tag="$1"
    local enabled_tags="$2"

    if [[ "$enabled_tags" == "*" ]]; then
        return 0
    fi

    IFS=',' read -r -a tags <<< "$enabled_tags"
    for raw_tag in "${tags[@]}"; do
        local enabled_tag
        enabled_tag="$(normalize_tag "$raw_tag")"
        if [[ "$enabled_tag" == "$tag" ]]; then
            return 0
        fi
    done
    return 1
}

model_has_selected_group() {
    local enabled_tags="$1"
    local model_name="$2"

    for ((gi=0; gi<num_groups; ++gi)); do
        local group_tag
        group_tag=$(jq -r ".test_groups[$gi].tag" "$CONFIG_FILE")
        if [[ ${#SELECTED_TAGS[@]} -gt 0 && -z "${SELECTED_TAGS[$group_tag]:-}" ]]; then
            continue
        fi
        if tag_enabled_for_model "$group_tag" "$enabled_tags" && group_runs_model "$gi" "$model_name"; then
            return 0
        fi
    done
    return 1
}

check_model_inputs() {
    if model_has_selected_group "$MIXTRAL_TEST_GROUPS" "mixtral"; then
        if [[ ! -f "$MIXTRAL_INPUT_BIN" ]]; then
            echo "Error: missing MIXTRAL_INPUT_BIN: $MIXTRAL_INPUT_BIN" | redact_log_paths >&2
            exit 1
        fi
        if [[ ! -f "$MIXTRAL_LLMC_FILEPATH" ]]; then
            echo "Error: missing MIXTRAL_LLMC_FILEPATH: $MIXTRAL_LLMC_FILEPATH" | redact_log_paths >&2
            exit 1
        fi
    fi
}

infini_run_cmd_for_test() {
    local model_bin="$1"
    local input_bin="$2"
    local llmc_filepath="$3"
    local arg_str="$4"
    local nproc_per_node="$5"

    printf './infini_run --nproc_per_node=%s %s --input_bin %q --llmc_filepath %q --device %q %s' \
        "$nproc_per_node" "$model_bin" \
        "$input_bin" "$llmc_filepath" "$DEVICE_BACKEND" "$arg_str"
}

# Run tests
num_basic_compile_commands=$(jq '.basic_compile_commands | length' "$CONFIG_FILE")
num_groups=$(jq '.test_groups | length' "$CONFIG_FILE")

if [[ "$num_basic_compile_commands" -eq 0 ]]; then
    echo "Error: No basic compile commands found in basic_compile_commands."
    exit 1
fi

selected_group_count=0
for ((gi=0; gi<num_groups; ++gi)); do
    group_tag=$(jq -r ".test_groups[$gi].tag" "$CONFIG_FILE")
    if [[ ${#SELECTED_TAGS[@]} -eq 0 || -n "${SELECTED_TAGS[$group_tag]}" ]]; then
        ((selected_group_count += 1))
    fi
done

if [[ "$selected_group_count" -eq 0 ]]; then
    echo "Error: No matching test groups found for --only-run=${ONLY_RUN_TAGS}"
    exit 1
fi

check_model_inputs

for ((id=0; id<num_basic_compile_commands; ++id)); do
    basic_compile_id=$(jq -r ".basic_compile_commands[$id].id" "$CONFIG_FILE")
    basic_compile_cmake=$(jq -r ".basic_compile_commands[$id].cmd" "$CONFIG_FILE")

    for build_profile in false true; do
        if [[ "$build_profile" == "true" && "$RUN_PROFILE_TEST" != "true" ]]; then
            continue
        fi

        build_id="$basic_compile_id"
        build_cmake="$basic_compile_cmake"
        profile_flag="no"
        log_suffix=""

        if [[ "$build_profile" == "true" ]]; then
            build_id="${basic_compile_id}_profile"
            profile_flag="yes"
            log_suffix="_profile"
        fi

        if [[ "$build_profile" == "true" ]]; then
            build_cmake="$(set_cmake_option "$build_cmake" "BUILD_TEST" "OFF")"
        else
            build_cmake="$(set_cmake_option "$build_cmake" "BUILD_TEST" "$(cmake_bool_value "$RUN_CTEST")")"
        fi
        build_cmake="$(set_cmake_option "$build_cmake" "PROFILE_MODE" "$(cmake_bool_value "$build_profile")")"

        LAST_CMAKE_CMD="$build_cmake"

        # always clean before another build
        clean_build_dir
        run_and_log "$LAST_CMAKE_CMD" "${build_id}" "no" "build"
        if [[ "$RUN_CTEST" == "true" && "$build_profile" != "true" ]]; then
            run_and_log "run_ctest" "ctest_${build_id}" "no" "ctest"
        fi

        for ((gi=0; gi<num_groups; ++gi)); do
            group_tag=$(jq -r ".test_groups[$gi].tag" "$CONFIG_FILE")
            if [[ ${#SELECTED_TAGS[@]} -gt 0 && -z "${SELECTED_TAGS[$group_tag]}" ]]; then
                continue
            fi

            num_tests=$(jq ".test_groups[$gi].tests | length" "$CONFIG_FILE")

            for ((ti=0; ti<num_tests; ++ti)); do
                test_id=$(jq -r ".test_groups[$gi].tests[$ti].id" "$CONFIG_FILE")
                nproc_per_node="$(jq -r ".test_groups[$gi].infini_run_args.nproc_per_node // empty" "$CONFIG_FILE")"
                if tag_enabled_for_model "$group_tag" "$GPT2_TEST_GROUPS" && group_runs_model "$gi" "gpt2"; then
                    LORA_WEIGHTS_DIR="$GPT2_LORA_WEIGHTS_DIR"
                    gpt2_arg_str="$(args_string_for_test "$gi" "$ti" "gpt2" "$test_id")"
                    if [[ -n "$nproc_per_node" ]]; then
                        gpt2_cmd="$(infini_run_cmd_for_test "./gpt2" "$GPT2_INPUT_BIN" "$GPT2_LLMC_FILEPATH" "$gpt2_arg_str" "$nproc_per_node")"
                    else
                        gpt2_cmd="${prefix}./gpt2 --input_bin ${GPT2_INPUT_BIN} --llmc_filepath ${GPT2_LLMC_FILEPATH} --device ${DEVICE_BACKEND} ${gpt2_arg_str}"
                    fi
                    run_and_log "$gpt2_cmd" "gpt2_${test_id}${log_suffix}" "$profile_flag" "$group_tag"
                fi

                if tag_enabled_for_model "$group_tag" "$LLAMA3_TEST_GROUPS" && group_runs_model "$gi" "llama3"; then
                    LORA_WEIGHTS_DIR="$LLAMA3_LORA_WEIGHTS_DIR"
                    llama3_arg_str="$(args_string_for_test "$gi" "$ti" "llama3" "$test_id")"
                    if [[ -n "$nproc_per_node" ]]; then
                        llama3_cmd="$(infini_run_cmd_for_test "./llama3" "$LLAMA3_INPUT_BIN" "$LLAMA3_LLMC_FILEPATH" "$llama3_arg_str" "$nproc_per_node")"
                    else
                        llama3_cmd="${prefix}./llama3 --input_bin ${LLAMA3_INPUT_BIN} --llmc_filepath ${LLAMA3_LLMC_FILEPATH} --device ${DEVICE_BACKEND} ${llama3_arg_str}"
                    fi
                    run_and_log "$llama3_cmd" "llama3_${test_id}${log_suffix}" "$profile_flag" "$group_tag"
                fi

                if tag_enabled_for_model "$group_tag" "$QWEN3_TEST_GROUPS" && group_runs_model "$gi" "qwen3"; then
                    qwen3_arg_str="$(args_string_for_test "$gi" "$ti" "qwen3" "$test_id")"
                    if [[ -n "$nproc_per_node" ]]; then
                        qwen3_cmd="$(infini_run_cmd_for_test "./qwen3" "$QWEN3_INPUT_BIN" "$QWEN3_LLMC_FILEPATH" "$qwen3_arg_str" "$nproc_per_node")"
                    else
                        qwen3_cmd="${prefix}./qwen3 --input_bin $QWEN3_INPUT_BIN --llmc_filepath $QWEN3_LLMC_FILEPATH --device ${DEVICE_BACKEND} $qwen3_arg_str"
                    fi
                    run_and_log "$qwen3_cmd" "qwen3_${test_id}${log_suffix}" "$profile_flag" "$group_tag"
                fi

                if tag_enabled_for_model "$group_tag" "$MIXTRAL_TEST_GROUPS" && group_runs_model "$gi" "mixtral"; then
                    mixtral_arg_str="$(args_string_for_test "$gi" "$ti" "mixtral" "$test_id")"
                    if [[ -n "$nproc_per_node" ]]; then
                        mixtral_cmd="$(infini_run_cmd_for_test "./mixtral" "$MIXTRAL_INPUT_BIN" "$MIXTRAL_LLMC_FILEPATH" "$mixtral_arg_str" "$nproc_per_node")"
                    else
                        mixtral_cmd="${prefix}./mixtral --input_bin ${MIXTRAL_INPUT_BIN} --llmc_filepath ${MIXTRAL_LLMC_FILEPATH} --device ${DEVICE_BACKEND} ${mixtral_arg_str}"
                    fi
                    run_and_log "$mixtral_cmd" "mixtral_${test_id}${log_suffix}" "$profile_flag" "$group_tag"
                fi
            done

            # Clean checkpoints from previous run to avoid disk overflow and stale state
            clean_checkpoints
        done
    done
done

echo -e "\n\033[1;32mAll done.\033[0m"

# Run comparison scripts if COMPARE_LOG_DIR is set
if [[ -n "$COMPARE_LOG_DIR" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

    echo -e "\n\033[1;36m============================================================\033[0m"
    echo -e "\033[1;36m[Comparison] Comparing logs with: ${COMPARE_LOG_DIR}\033[0m" | redact_log_paths
    echo -e "\033[1;36m============================================================\033[0m"

    # Run compare_loss.py
    echo -e "\n\033[1;33m[Running] compare_loss.py\033[0m"
    python3 "${SCRIPT_DIR}/compare_loss.py" "$COMPARE_LOG_DIR" "$LOG_DIR" 2>&1 | redact_log_paths || true

    # Run compare_tps.py
    echo -e "\n\033[1;33m[Running] compare_tps.py\033[0m"
    python3 "${SCRIPT_DIR}/compare_tps.py" "$COMPARE_LOG_DIR" "$LOG_DIR" 2>&1 | redact_log_paths || true

    echo -e "\n\033[1;32mComparison completed.\033[0m"
else
    echo -e "\n\033[1;33m============================================================\033[0m"
    echo -e "\033[1;33m[WARNING] COMPARE_LOG_DIR is not set. Skipping comparison.\033[0m"
    echo -e "\033[1;33m         To enable comparison, set 'variables.COMPARE_LOG_DIR' in $(basename -- "$CONFIG_FILE")\033[0m"
    echo -e "\033[1;33m         or export COMPARE_LOG_DIR=/path/to/baseline_logs before running.\033[0m"
    echo -e "\033[1;33m============================================================\033[0m"

    echo -e "\n\033[1;33mRun comparison manually:\033[0m"
    echo "python3 compare_loss.py \"/path/to/baseline_logs\" \"$LOG_DIR\"" | redact_log_paths
    echo "python3 compare_tps.py \"/path/to/baseline_logs\" \"$LOG_DIR\"" | redact_log_paths
fi

echo -e "\n\033[1;36m[END OF TEST] Cleaning build directory after all tests\033[0m"
clean_build_dir

echo -e "\n\033[1;33mNext step:\033[0m"
echo "python3 write_to_feishu_sheet.py token.json --log-dir \"$(realpath "$RUN_OUTPUT_DIR")\"" | redact_log_paths

print_test_summary
if (( ${#FAILED_TEST_CASES[@]} > 0 )); then
    exit 1
fi
exit 0

# Close the block opened near the top of the file to preload this script before execution.
}
