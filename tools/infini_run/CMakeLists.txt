add_executable(infini_run infini_run.cc rendezvous_server.cc)
target_link_libraries(infini_run PRIVATE
  gflags
  glog
)
