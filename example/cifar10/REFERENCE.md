# å‚è€ƒèµ„æºè¯´æ˜ï¼ˆREFERENCE.mdï¼‰

æœ¬æ¬¡èµ›é¢˜ï¼ˆ2026 ç§‹å­£å¯å…ƒäººå·¥æ™ºèƒ½å¤§èµ› â€” èµ›é“äºŒ èµ›é¢˜äºŒï¼šInfiniTrain å°å‹è§†è§‰æ¨¡å‹è®­ç»ƒæ”¯æŒï¼‰æäº¤çš„å…¨éƒ¨ C++/CUDA ç®—å­å®ç°ã€Autograd å°è£…ã€Module/Optimizer æ‰©å±•ã€CIFAR-10 æ•°æ®é›†åŠ è½½ä¸ DDP è®­ç»ƒç¤ºä¾‹ã€Checkpoint è¯»å†™åŠæ•°å€¼å¯¹é½éªŒè¯è„šæœ¬å‡ç”±å‚èµ›é€‰æ‰‹ **é—«è¶…ç¾ï¼ˆå¯å¿†æ™ºå­˜ / `yanchaomei`ï¼‰** ç‹¬ç«‹è®¾è®¡ä¸ç¼–å†™ã€‚

å®ç°è¿‡ç¨‹ä¸­å‚è€ƒçš„å…¬å¼€å­¦æœ¯è®ºæ–‡ã€å®˜æ–¹æ¡†æ¶æ•°å­¦å®šä¹‰åŠæ ‡å‡†æ•°æ®é›†è§„èŒƒå¦‚ä¸‹ï¼š

1. **PyTorch & TorchVision å®˜æ–¹æ–‡æ¡£ä¸æ•°å­¦å®šä¹‰**
   - **é“¾æ¥**ï¼šhttps://github.com/pytorch/pytorch ã€https://github.com/pytorch/vision
   - **å¼€æºåè®®**ï¼šBSD-3-Clause
   - **å‚è€ƒå†…å®¹**ï¼š`nn.Conv2d`ã€`nn.BatchNorm2d`ï¼ˆå«æ— åæ–¹å·®æ›´æ–° `running_var` ä¸ train/eval è¡Œä¸ºï¼‰ã€`nn.ReLU`ã€`nn.ReLU6`ã€`nn.MaxPool2d`ã€`nn.AdaptiveAvgPool2d`ã€`nn.Flatten`ã€`nn.init.kaiming_normal_` åŠ `torch.optim.SGD`ï¼ˆå« `momentum` ä¸ `weight_decay` æ›´æ–°å…¬å¼ï¼‰çš„å…¬å¼€æ•°å­¦å®šä¹‰ä¸æ¥å£è¯­ä¹‰ï¼›`ResNet-18`ï¼ˆCIFAR-10 3Ã—3 stride-1 stem å˜ä½“ï¼‰ä¸ `MobileNetV2`ï¼ˆCIFAR-10 é€‚é… strideï¼‰çš„å±‚ç»“æ„ä¸æƒé‡å‘½åè§„èŒƒï¼Œç”¨äºç¡®ä¿ä¸ PyTorch å‚è€ƒæ¨¡å‹çš„ 1:1 æ•°å€¼å¯¹é½éªŒè¯ã€‚
   - **ç‹¬ç«‹å¼€å‘ä¸ä¼˜åŒ–è¯´æ˜**ï¼šå…¨éƒ¨ CPU/CUDA å‰åå‘å†…æ ¸ã€InfiniTrain Autograd/Module/Dispatcher æ³¨å†Œã€`Conv2d` é›¶ä¾èµ–è‡ªç ”å¤šè·¯å¾„ CUDA å†…æ ¸ï¼ˆDepthwise ä¸“ç”¨ kernelã€1Ã—1 é›¶ im2col Strided-Batched GEMMã€åˆ†å— im2col + cuBLAS SGEMMã€ç¡®å®šæ€§ gather col2imã€çº¿ç¨‹å±€éƒ¨å¯å¤ç”¨æ˜¾å­˜å·¥ä½œåŒºï¼‰ä¸å¯é€‰ç¡®å®šæ€§ cuDNN åç«¯ã€FP64 ç»Ÿè®¡ç´¯åŠ  `BatchNorm2d`ã€èåˆ `SGDAccumulateGrad` å†…æ ¸åŠå®Œæ•´ DDP è®­ç»ƒ/Checkpoint ç»­è®­æµç¨‹å‡ä¸ºç‹¬ç«‹ä»é›¶å®ç°ã€‚

2. **Deep Residual Learning for Image Recognition (ResNet) & MobileNetV2 åŸå§‹è®ºæ–‡**
   - **é“¾æ¥**ï¼šhttps://arxiv.org/abs/1512.03385 ã€https://arxiv.org/abs/1801.04381
   - **å‚è€ƒå†…å®¹**ï¼šæ®‹å·®å—ï¼ˆBasicBlockï¼‰ä¸å€’æ®‹å·®å—ï¼ˆInvertedResidualï¼‰ç»“æ„å®šä¹‰åŠè¶…å‚æ•°é…ç½®ã€‚
   - **ç‹¬ç«‹å¼€å‘è¯´æ˜**ï¼šåŸºäº InfiniTrain `nn::CloneableModule` ä¸ `nn::Sequential` ç‹¬ç«‹æ„å»º C++ æ¨¡å‹å®ç°ã€‚

3. **CIFAR-10 å®˜æ–¹äºŒè¿›åˆ¶æ•°æ®é›†æ ¼å¼**
   - **é“¾æ¥**ï¼šhttps://www.cs.toronto.edu/~kriz/cifar.html
   - **å‚è€ƒå†…å®¹**ï¼š`data_batch_{1..5}.bin` / `test_batch.bin` æ¯æ¡æ ·æœ¬ `1 byte label + 3072 bytes CHW uint8` çš„æ ‡å‡†äºŒè¿›åˆ¶æ ¼å¼è¯´æ˜ã€‚
   - **ç‹¬ç«‹å¼€å‘è¯´æ˜**ï¼šåœ¨ `example/cifar10/dataset.{h,cc}` ä¸­ç‹¬ç«‹å®ç° OpenMP æ‰¹æ„å»ºã€æ•°æ®å¢å¼ºä¸æ— é‡å ç¡®å®šæ€§ DDP åˆ†ç‰‡é€»è¾‘ã€‚
## 4. ±¾ PR ÔöÁ¿¹±Ï×Óë»ù´¡À´Ô´ÅûÂ¶£¨ÁºÁ¦Ùâ / `lkhhfd1`£©

±¾ PR »ùÓÚ **PR#278£¨×÷ÕßãÆ³¬ÃÀ£¬`yanchaomei`£¬commit `f0df15c`£©** µÄ CIFAR-10 vision ÑµÁ·ÊµÏÖ£¬·ÖÖ§´Ó `pr278` checkout ºóÔÚÔöÁ¿ÎÄ¼şÖĞµş¼ÓÒÔÏÂ¹¤×÷£¬**»ù´¡ÊµÏÖ°æÈ¨ÓëÊğÃû¹éÔ­×÷ÕßËùÓĞ**£º

| À´Ô´ | Ğí¿É/ĞÔÖÊ | ÔÚ±¾ PR ÖĞµÄ½ÇÉ« |
| --- | --- | --- |
| PR#278£¨`InfiniTensor/InfiniTrain` pull/278£¬ãÆ³¬ÃÀ£© | ÈüÊÂ²ÎÈüÊµÏÖ / Apache-2.0 ²Ö¿â | »ù´¡´úÂë£ºvision ops¡¢ResNet-18/MobileNetV2¡¢CIFAR-10 ¼ÓÔØÓë DDP¡¢Checkpoint ³õ°æ |
| InfiniTrain ×Ô´ø `autocast.h` / `gpt2/main.cc` | ±¾²Ö¿â¼ÈÓĞ Apache-2.0 ´úÂë | »ìºÏ¾«¶È»úÖÆ²Î¿¼£º`AutocastGuard`¡¢`kOpCastPolicyMap`¡¢`Function::Apply` ×Ô¶¯×ª»»Á´ |
| PyTorch autocast ¹Ù·½ÎÄµµ£¨BSD-3-Clause£¬¼û [1]£© | ¹«¿ªÊıÑ§¶¨Òå | Ëã×Ó¾«¶È²ßÂÔ²Î¿¼£ºConv2d¡úµÍ¾«¶È£¬BN/ReLU/ReLU6/MaxPool/AdaptiveAvgPool¡úFP32 |

ÔöÁ¿ÊµÏÖ£¨¾ùÎª±¾ÈË¶ÀÁ¢Íê³É£©£º
- `infini_train/include/autocast.h`£ºĞÂÔöÊÓ¾õËã×Ó cast-policy Ó³Éä¡£
- `example/cifar10/main.cc`£º`--amp` / `--amp_dtype` ¿ª¹ØÓë `AutocastGuard`£¨Ç°Ïò¿ª¡¢·´ÏòÇ° Disable£©¡£
- `infini_train/src/kernels/cpu/amp_compat.h` + 7 ¸ö CPU kernel£ºBF16/FP16 ¡ú FP32 Éı¿í¼æÈİ²ã£¨CUDA Ô­ÉúÂ·¾¶Î´¸Ä£©¡£
- `example/cifar10/checkpoint_io.{h,cc}` / `main.cc`£ºscheduler ×´Ì¬Óë `std::mt19937` RNG ×Ö½ÚÁ÷³Ö¾Ã»¯Óë»Ö¸´¡£
- `ÆôÔª´óÈüµ÷ÑĞ/T2-2-2_»ìºÏ¾«¶ÈÓëCheckpoint²îÒì»¯_Êµ²â±¨¸æ.md`£ºÊµ²âÊı¾İÓë²îÒìËµÃ÷£¨´æÓÚ±¾µØ¹¤×÷Çø£¬·Ç²Ö¿âÎÄ¼ş£©¡£

ÔöÁ¿¹±Ï×Õß£ºÁºÁ¦Ùâ£¨GitHub ID: `lkhhfd1`£©£¬ÈÕÆÚ£º2026Äê12ÔÂ1ÈÕ
