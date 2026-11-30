# Changelog

## [0.4.18](https://github.com/kindlingai/tessera/compare/v0.4.17...v0.4.18) (2026-11-30)


### Performance

* **cuda-rocm-trellis:** add 32-row pre-staged trellis tile and skip split-K at base&gt;=32 ([#1402](https://github.com/kindlingai/tessera/issues/1402)) ([8564df2](https://github.com/kindlingai/tessera/commit/8564df2f799bd745079cf08ec455bba4d885d999))
* **device-linear:** use 64-row tiled fast_stacked_wide from M=17 ([#1403](https://github.com/kindlingai/tessera/issues/1403)) ([51ef30d](https://github.com/kindlingai/tessera/commit/51ef30d6f9cdcc54e2186d13ee77d7d59316eb30))

## [0.4.17](https://github.com/kindlingai/tessera/compare/v0.4.16...v0.4.17) (2026-11-30)


### Features

* **hy4:** ship HF-pinned v3 best-default recipes with DFly2 mtp=5 ([#1391](https://github.com/kindlingai/tessera/issues/1391)) ([c259489](https://github.com/kindlingai/tessera/commit/c259489888a1a166b437f5f18d943708907e31a6))
* **kv:** support INT4 MLA KV latent (--kv-dtype int4) ([#1381](https://github.com/kindlingai/tessera/issues/1381)) ([cc71c68](https://github.com/kindlingai/tessera/commit/cc71c68cc17555516a57675c0608a2df4f3c19e7))
* **lower:** write the cover search to TESSERA_LOWER_REPORT ([#1400](https://github.com/kindlingai/tessera/issues/1400)) ([539a39a](https://github.com/kindlingai/tessera/commit/539a39a70e8d787c9a010380a8c12a0c08e38013))
* **serve:** add OpenAI /v1/responses endpoint with pluggable store ([#1392](https://github.com/kindlingai/tessera/issues/1392)) ([c5752a3](https://github.com/kindlingai/tessera/commit/c5752a3e5124dd29cd3be1071013ff4e791de824))


### Bug Fixes

* **gpukit:** find HIP in ROCm core folders and name each GPU load error ([#1399](https://github.com/kindlingai/tessera/issues/1399)) ([28c35eb](https://github.com/kindlingai/tessera/commit/28c35eb4e1a079d21b1006eaf5fe7c214f941bdd))
* **npm:** refuse a platform package of another version ([#1385](https://github.com/kindlingai/tessera/issues/1385)) ([a59483b](https://github.com/kindlingai/tessera/commit/a59483b9556b893e5532362241b80cc4cc18e0c7))


### Performance

* **cuda-rocm-kernels:** 8-row double-buffered coalesced cuda_gate_mm_norm ([#1360](https://github.com/kindlingai/tessera/issues/1360)) ([9c86520](https://github.com/kindlingai/tessera/commit/9c86520da0699fb4a99eb37da500e7902385484f))
* **cuda:** evict streaming bf16 and trellis weights and guard NT=8 tiles ([#1390](https://github.com/kindlingai/tessera/issues/1390)) ([55fb938](https://github.com/kindlingai/tessera/commit/55fb938ecd324efe34f4e23c512cd9e87031c920))
* **device-linear:** add pre-quantized 64x64 s512 MXFP8 kernels for M=2..64 ([#1382](https://github.com/kindlingai/tessera/issues/1382)) ([261df09](https://github.com/kindlingai/tessera/commit/261df095140b83f7048ed22184d39e3b2a9c5bab))
* **device-linear:** avoid O(N^2) reader scans in find_multi_group ([#1395](https://github.com/kindlingai/tessera/issues/1395)) ([d20f4df](https://github.com/kindlingai/tessera/commit/d20f4df348bb6e88327acbe61b54f97dfbcea095))
* **device-linear:** evict streaming int4_r64 weights from L2 ([#1398](https://github.com/kindlingai/tessera/issues/1398)) ([b1b1e66](https://github.com/kindlingai/tessera/commit/b1b1e665450e3b6506ab9d61b9b30c6ccc7e43cd))
* **glm53-moe:** use TC router from M=7 and skip empty row tiles ([#1394](https://github.com/kindlingai/tessera/issues/1394)) ([674cb78](https://github.com/kindlingai/tessera/commit/674cb78cbaac7f8b96eaa9e7c90da0d739a47d71))
* **linear:** cache loop-trip ops and speed up propose and load_key ([#1401](https://github.com/kindlingai/tessera/issues/1401)) ([d224f10](https://github.com/kindlingai/tessera/commit/d224f104d1ae478083df7353c9f094823a2ea78d))
* **lower:** cut allocations and redundant lookups in select ([#1384](https://github.com/kindlingai/tessera/issues/1384)) ([802b925](https://github.com/kindlingai/tessera/commit/802b925fa47ee66f3d46fb85481aa09af71e864a))
* **speculate:** maximize harmonic mean throughput in batch adaptive allocator ([#1393](https://github.com/kindlingai/tessera/issues/1393)) ([ed1c043](https://github.com/kindlingai/tessera/commit/ed1c04306812766c3ed62366fc889cf96d1ccfec))

## [0.4.16](https://github.com/kindlingai/tessera/compare/v0.4.15...v0.4.16) (2026-11-30)


### Features

* **models,bundle,tasks:** add native Qwen3.5 vision support ([#1377](https://github.com/kindlingai/tessera/issues/1377)) ([7a989a7](https://github.com/kindlingai/tessera/commit/7a989a7d87b159d9df0066b5136c9011e2e5302e))


### Performance

* **cuda-rocm-attention:** add CUDA tensor-core split-K FP8 verify attention ([#1352](https://github.com/kindlingai/tessera/issues/1352)) ([bd58168](https://github.com/kindlingai/tessera/commit/bd58168b7185bb311940adb6829d3b5a45d04098))
* **device-linear:** vectorize mx8 epilogue and stop unrolling store loop ([#1356](https://github.com/kindlingai/tessera/issues/1356)) ([4c6c4f3](https://github.com/kindlingai/tessera/commit/4c6c4f32d79ccaff75ebc963ca4c2b9213b97bbd))
* **glm53-moe:** parallelize route top-8 pick, tile router to 64x32, and use ks1=2 at M=24..32 ([#1375](https://github.com/kindlingai/tessera/issues/1375)) ([afb6317](https://github.com/kindlingai/tessera/commit/afb63173a84ff48048a3ca4838f3108cb16f6ba7))
* **sim:** scale nvidia compute time by active SM share ([#1357](https://github.com/kindlingai/tessera/issues/1357)) ([34f208b](https://github.com/kindlingai/tessera/commit/34f208b79b62f231ec1d7457f58afa1df908c999))

## [0.4.15](https://github.com/kindlingai/tessera/compare/v0.4.14...v0.4.15) (2026-11-30)


### Performance

* **device-linear:** add multi-output r64 MXFP8 kernels with fused split-K for M=17..64 ([#1365](https://github.com/kindlingai/tessera/issues/1365)) ([e35e8d8](https://github.com/kindlingai/tessera/commit/e35e8d81a4d9b32310f938c1bbb58f42dae7cb9d))
* **glm53-moe:** eliminate 56B register spill in glm53_fc1_pf ([#1363](https://github.com/kindlingai/tessera/issues/1363)) ([4205c72](https://github.com/kindlingai/tessera/commit/4205c723779948c3ec1a9e3ce1f72b2a052620e9))
* **glm53-moe:** use L2 evict-first on weights, overlap fc1_pf loads, and raise prefill crossover to 32 ([#1374](https://github.com/kindlingai/tessera/issues/1374)) ([06fa620](https://github.com/kindlingai/tessera/commit/06fa620cc1b0f8075b04e966a616f4f69b6ca79a))
* **glm53-moe:** use slot_cap=8 at M=32 ([#1372](https://github.com/kindlingai/tessera/issues/1372)) ([8601eba](https://github.com/kindlingai/tessera/commit/8601eba121970d52fc5c2ddd06e9a9d50cc7b37c))
* **speculate:** add per-slot MTP fallback and overlap tap reads in batched dual mode ([#1373](https://github.com/kindlingai/tessera/issues/1373)) ([539c672](https://github.com/kindlingai/tessera/commit/539c6729ae642160a55c16c26ae8ea97313d9e32))

## [0.4.14](https://github.com/kindlingai/tessera/compare/v0.4.13...v0.4.14) (2026-11-30)


### Features

* **bundle,serve:** add --head-dtype flag to repack lm_head on load ([#1310](https://github.com/kindlingai/tessera/issues/1310)) ([a8b54c6](https://github.com/kindlingai/tessera/commit/a8b54c669d30a3192a6346b79f04427d49f149db))
* **engine,models,bundle:** serve untied Qwen3.5 embed_tokens from host PleStore ([#1313](https://github.com/kindlingai/tessera/issues/1313)) ([26b9dad](https://github.com/kindlingai/tessera/commit/26b9dad5aeec48a7c392f33f5fac1607cbe19254))
* **models,engine,speculate,bundle:** add headless Qwen3.5 MTP with adaptive DraftVocab ([#1341](https://github.com/kindlingai/tessera/issues/1341)) ([5b2e5c0](https://github.com/kindlingai/tessera/commit/5b2e5c01c74b7435dc92235c7183688d68fc7a92))
* wire VisionTower and --vision-path into speculative serving ([#1279](https://github.com/kindlingai/tessera/issues/1279)) ([dd2397a](https://github.com/kindlingai/tessera/commit/dd2397a2574f354f6c92c86e81a6a6d7b938cea9))


### Bug Fixes

* **attention:** write keep spare during Peeks in conv_rows_cuda ([#1327](https://github.com/kindlingai/tessera/issues/1327)) ([7bced43](https://github.com/kindlingai/tessera/commit/7bced43ce8732caf92623911cc50a0cd7a4872b0))
* **cli:** print the tessera command in the generated model tables ([64ae235](https://github.com/kindlingai/tessera/commit/64ae235a604d0ae0dc8fdd6014de9164743f8af7))
* **cli:** use Metal working set for macOS available memory sizing ([#1316](https://github.com/kindlingai/tessera/issues/1316)) ([850854b](https://github.com/kindlingai/tessera/commit/850854bd3c333366bb505fcf18f52cf4837b903c))
* **engine,serve:** scale host-tier index cap to RAM budget and sync pool open ([#1312](https://github.com/kindlingai/tessera/issues/1312)) ([c7c3507](https://github.com/kindlingai/tessera/commit/c7c35071f1f9caf0b25c9154de25aa55283439e3))
* **hooks:** keep 2048 as context bucket floor when cap is 2048 ([#1296](https://github.com/kindlingai/tessera/issues/1296)) ([91fe7b5](https://github.com/kindlingai/tessera/commit/91fe7b5cfd426a2b7e4225fdb5455d855e8dc5bc))
* **run-device:** fit expert pager after reuse_weights grows plan buffers ([#1311](https://github.com/kindlingai/tessera/issues/1311)) ([dc06111](https://github.com/kindlingai/tessera/commit/dc061113569fc11f6355b28f98774c2383d86d02))
* **run,run-device:** step-round large scratch and free before OOM retry ([#1319](https://github.com/kindlingai/tessera/issues/1319)) ([5bea450](https://github.com/kindlingai/tessera/commit/5bea45067475d38adb0942c5e2ae3c8eea1a6776))
* **speculate:** commit accepted stateful recurrent rows in BatchMtp ([#1317](https://github.com/kindlingai/tessera/issues/1317)) ([56ab3f6](https://github.com/kindlingai/tessera/commit/56ab3f6c778677aebcb6d36cab14de33abb01dcf))


### Performance

* **arx:** raise TWO_SHOT_BYTES to 512 KiB so M&lt;=48 stays on one_norm ([#1321](https://github.com/kindlingai/tessera/issues/1321)) ([253e611](https://github.com/kindlingai/tessera/commit/253e611b8158ca1c1d1b05b0c4e5fe2f436b0fc1))
* **attention:** fast-path contiguous conv_span_cuda and single-warp conv_rows_cuda ([#1335](https://github.com/kindlingai/tessera/issues/1335)) ([43d8bdf](https://github.com/kindlingai/tessera/commit/43d8bdf63d9cfec350556a7a9555abf43effc7f2))
* **cuda-rocm-kernels:** fuse BF16 gate projections, tanh blend, and RMSNorm on CUDA ([#1334](https://github.com/kindlingai/tessera/issues/1334)) ([0205124](https://github.com/kindlingai/tessera/commit/020512469aae296f96dae1db61b10988c4f24659))
* **cuda-rocm-trellis:** add MXFP8 tensor-core prefill kernels for picked trellis MoE ([#1349](https://github.com/kindlingai/tessera/issues/1349)) ([2bbd2d7](https://github.com/kindlingai/tessera/commit/2bbd2d75a71dc25022a9ab76d52980930aa74457))
* **cuda-rocm-trellis:** parallelize ptr_group prefix scan for buckets &lt;= 256 ([#1323](https://github.com/kindlingai/tessera/issues/1323)) ([f619b1c](https://github.com/kindlingai/tessera/commit/f619b1c09f67fc528ed9c66a0a86432d2ca4c105))
* **cuda-rocm-trellis:** remove small-M split-K bypass and target 192 CTAs ([#1354](https://github.com/kindlingai/tessera/issues/1354)) ([8ae109f](https://github.com/kindlingai/tessera/commit/8ae109f0643d90c3d834420ca07c628d7c75bbc2))
* **cuda:** add N=8 coalesced-16 BF16 GEMM kernel for narrow outputs ([#1302](https://github.com/kindlingai/tessera/issues/1302)) ([ac0d0ce](https://github.com/kindlingai/tessera/commit/ac0d0ce97925670ec31a6aa02d892834963d377c))
* **cuda:** eliminate attn_res local-memory spill and cache small joined pass ([#1299](https://github.com/kindlingai/tessera/issues/1299)) ([40916ef](https://github.com/kindlingai/tessera/commit/40916ef70a35fb09dd18984fd42564e88fe74afb))
* **cuda:** lift FP8 flash_sunk_cuda to 3 CTAs/SM and fuse softmax scale ([#1303](https://github.com/kindlingai/tessera/issues/1303)) ([dbb187e](https://github.com/kindlingai/tessera/commit/dbb187e5ad08084c670b21c6e2a170da3b46017f))
* **cuda:** stage 16 FP8 KV tokens in decode verify attention ([#1301](https://github.com/kindlingai/tessera/issues/1301)) ([d0dc489](https://github.com/kindlingai/tessera/commit/d0dc489954199986e4272a0409f0423eeafb4dc5))
* **device-grid:** use gpu-scope release/acquire for ARX ST_GO ([#1343](https://github.com/kindlingai/tessera/issues/1343)) ([52e766b](https://github.com/kindlingai/tessera/commit/52e766b64e8a508dbb0cd17caeade2135472a190))
* **device-linear:** add competing wide-SM MXFP8 split-K rule ([#1318](https://github.com/kindlingai/tessera/issues/1318)) ([9e0ee6b](https://github.com/kindlingai/tessera/commit/9e0ee6b3696d71fdc40d21aa872281a6bc5a32a1))
* **device-linear:** add K_STEP=512 coalesced MXFP8 matmul path ([#1348](https://github.com/kindlingai/tessera/issues/1348)) ([4e55350](https://github.com/kindlingai/tessera/commit/4e55350bf948e415712d6ad9dd7bc3746ef232dc))
* **device-linear:** add K_STEP=512 coalesced path to mxfp8 r64 matmul ([#1355](https://github.com/kindlingai/tessera/issues/1355)) ([b2e4873](https://github.com/kindlingai/tessera/commit/b2e48738e98672e08698f6e61b424e0815fd48d3))
* **device-linear:** add MXFP8 r32 and multi-output r32 kernels for M=17..32 ([#1331](https://github.com/kindlingai/tessera/issues/1331)) ([ccbd7c5](https://github.com/kindlingai/tessera/commit/ccbd7c56d99dd34276f7745b8138c34405f709b8))
* **device-linear:** align multi split-K threshold and route large-N bf16 to Bf16Tall ([#1298](https://github.com/kindlingai/tessera/issues/1298)) ([e175a04](https://github.com/kindlingai/tessera/commit/e175a0423c12444f841a42afd34aa1a84d750563))
* **device-linear:** double-buffer MXFP8 r8/r16 ld_nc4 loads and use 6 CTAs/SM for r8 ([#1297](https://github.com/kindlingai/tessera/issues/1297)) ([43ac7ce](https://github.com/kindlingai/tessera/commit/43ac7ced0c0b9198fdfdb879e8d81da6fd5991f2))
* **device-linear:** propose r64/r64_sk for M=17..32 and r16_sk for narrow-N M=17..64 ([#1347](https://github.com/kindlingai/tessera/issues/1347)) ([87f3f1d](https://github.com/kindlingai/tessera/commit/87f3f1d3f57c6f54866062bf6e9e17cc2e6c5af4))
* **device-linear:** use BK=64 coalesced loads in bf16 tensor-core matmul ([#1353](https://github.com/kindlingai/tessera/issues/1353)) ([9b6d958](https://github.com/kindlingai/tessera/commit/9b6d958492f967fe2dc1c3edb84a21e0a540113e))
* **engine,serve:** warm Role::Logits decode plans and walk own_rows buckets ([#1300](https://github.com/kindlingai/tessera/issues/1300)) ([2df274b](https://github.com/kindlingai/tessera/commit/2df274b3ac472b5da4a9fe29203c0c8946e70536))
* **engine,speculate,serve:** warm stateful verify, short prefill, and drafter plans ([#1326](https://github.com/kindlingai/tessera/issues/1326)) ([30be480](https://github.com/kindlingai/tessera/commit/30be480afbe0cb9805b7ca47cfb26913c4b46716))
* **glm53-moe:** add 32x32 BF16 TC router and 3-CTA 32-row fc1_pf slots ([#1337](https://github.com/kindlingai/tessera/issues/1337)) ([e722ba8](https://github.com/kindlingai/tessera/commit/e722ba871befad8005c5df71865e51013eb3538f))
* **glm53-moe:** double-buffer weight tiles and use fc2_pf for decode ([#1351](https://github.com/kindlingai/tessera/issues/1351)) ([40c20cd](https://github.com/kindlingai/tessera/commit/40c20cd302685d7e1f273149e87dd67cf56ff753))
* **glm53-moe:** inline MX8 activation turn in fc1_pf and lower prefill threshold to 16 ([#1325](https://github.com/kindlingai/tessera/issues/1325)) ([6b2e995](https://github.com/kindlingai/tessera/commit/6b2e995cb3cd857473350bf7a186fdcf948c0a17))
* **glm53-moe:** use MX8 MMA and lower split factors in fc1/fc2 ([#1344](https://github.com/kindlingai/tessera/issues/1344)) ([778a49d](https://github.com/kindlingai/tessera/commit/778a49dc50dea936be93cd812d71b234be743f51))
* **glm53-moe:** use slot_cap=8 (4 CTAs/SM) for M=33..64 prefill MoE ([#1358](https://github.com/kindlingai/tessera/issues/1358)) ([aa268e4](https://github.com/kindlingai/tessera/commit/aa268e46ac2c66749c9450b42c707560e919b9e1))
* **metal-attention,lower:** skip spare kept-state allocation for no-spare peeking kernels ([#1308](https://github.com/kindlingai/tessera/issues/1308)) ([a02e172](https://github.com/kindlingai/tessera/commit/a02e17251a64d6c3c9463ac9bcf9e468fb3c6af1))
* **metal-linear,gpukit:** use add-sub E4M3 rounding with safe_math in trellis_metal ([#1340](https://github.com/kindlingai/tessera/issues/1340)) ([9b33f03](https://github.com/kindlingai/tessera/commit/9b33f0334f54657bc0383e4a1d879cbb9a6a0e4b))
* **rocm-linear:** BF16 WMMA K=128 tiles and BM=8 fdot2 grouped MoE decode ([#1106](https://github.com/kindlingai/tessera/issues/1106)) ([17d836d](https://github.com/kindlingai/tessera/commit/17d836db5047ee5d21092923afbdaece18a348f5))
* **rocm:** DeltaNet and conv1d kernels, head 256 attention, Q4_0 GEMV/GEMM, E4M3 cache budget and BF16 split-K ([#1254](https://github.com/kindlingai/tessera/issues/1254)) ([8f519bd](https://github.com/kindlingai/tessera/commit/8f519bddfe7d7db511b05d7da3533af01dc20c2f))
* **rocm:** F32 GEMV/GEMM, on-GPU sampling, FP8 flash_sunk, fused lm_head argmax and PLE prefix reuse ([#1247](https://github.com/kindlingai/tessera/issues/1247)) ([a244322](https://github.com/kindlingai/tessera/commit/a244322c53d6c3aa8c19e870a5b5fbc56d5360cb))
* **rocm:** replan dedupe, E4M3 pf64/pf128, rocm argmax, INT4 WMMA and fused MoE gate/up/SwiGLU ([#1217](https://github.com/kindlingai/tessera/issues/1217)) ([eaae355](https://github.com/kindlingai/tessera/commit/eaae3553be8a21eb941d8dca675aa950605ed70e))
* **rocm:** WMMA grouped verify, prompt-boundary snapshot, E4M3 prefill cache and BF16 BK=64 GEMM ([#1330](https://github.com/kindlingai/tessera/issues/1330)) ([c8bfcb0](https://github.com/kindlingai/tessera/commit/c8bfcb0e69f9df466ba6d9131fc64e923a8b7423))
* **speculate,hooks,serve:** batch DFlash in dual mode and coalesce tap reads ([#1324](https://github.com/kindlingai/tessera/issues/1324)) ([37b5930](https://github.com/kindlingai/tessera/commit/37b593083992a0d86ebf4705880cb14dae0161c7))
* **speculate,serve:** warm MTP decode and catchup plans at startup ([#1350](https://github.com/kindlingai/tessera/issues/1350)) ([37e1d0f](https://github.com/kindlingai/tessera/commit/37e1d0fa30da2194d49f6148197753e585821483))
* **speculate:** avoid strided over-reads and overlap DFlash launch with tap reads ([#1362](https://github.com/kindlingai/tessera/issues/1362)) ([0de682a](https://github.com/kindlingai/tessera/commit/0de682a147ffa5bbe34aaf24726cf0630e85b8b5))
* **speculate:** defer unused MTP catchup flushes during batched DFlash ([#1359](https://github.com/kindlingai/tessera/issues/1359)) ([b7bbd99](https://github.com/kindlingai/tessera/commit/b7bbd999fb0c197685f37a7e9a6cdb8ff2d36e2f))
* **speculate:** forward Sum::sum_add_norm in SharedSum ([#1304](https://github.com/kindlingai/tessera/issues/1304)) ([7b06176](https://github.com/kindlingai/tessera/commit/7b061762c2b0db35fd8e2afb60d35c7c8a61c921))
* **speculate:** shorten prose DFlash dwell and extend probe backoff ([#1361](https://github.com/kindlingai/tessera/issues/1361)) ([8704934](https://github.com/kindlingai/tessera/commit/870493445132816ccc2a1d6cdbbcc101f11ee3ad))

## [0.4.13](https://github.com/kindlingai/tessera/compare/v0.4.12...v0.4.13) (2026-11-30)


### Features

* **bundle,serve:** load Hy4 DFly2 sidecar weights and wire --mtp serving with vision ([#1237](https://github.com/kindlingai/tessera/issues/1237)) ([f32cf3e](https://github.com/kindlingai/tessera/commit/f32cf3e185f3342efce3c6cad51802bb6c0d58b4))
* **platform:** warn at load on memory pressure or a shared GPU ([#1278](https://github.com/kindlingai/tessera/issues/1278)) ([541cd82](https://github.com/kindlingai/tessera/commit/541cd825e377b901a48f5559f88e3b0e87fbb18c))


### Bug Fixes

* **release:** check usage through --help ([#1286](https://github.com/kindlingai/tessera/issues/1286)) ([22b2b62](https://github.com/kindlingai/tessera/commit/22b2b62e789372956d1e5b8dabe2db376e784b63))
* **serve:** pass the load to open_target in the DFly2 path ([f312222](https://github.com/kindlingai/tessera/commit/f312222edbfe003c88e1e5114aa7cac052925953))


### Performance

* **attention:** add single-launch vectorized conv_rows_cuda for short and multi-slot verify batches ([#1289](https://github.com/kindlingai/tessera/issues/1289)) ([fdb355d](https://github.com/kindlingai/tessera/commit/fdb355d67e1d043f1c2de50df46f9e5b27659685))
* **device-linear:** native MXFP8 MMA and double-buffered staging in r64 on sm_120+ ([#1282](https://github.com/kindlingai/tessera/issues/1282)) ([cc80aeb](https://github.com/kindlingai/tessera/commit/cc80aeb457cdc66005c1ad9220d13e2ff2572c24))
* **device-rules:** guard CUDA M&lt;=64 decode-verify routing to keys&lt;=4096 ([#1280](https://github.com/kindlingai/tessera/issues/1280)) ([437e1bf](https://github.com/kindlingai/tessera/commit/437e1bf484f4bcbb553a643bcda8fbfb3aae4ff6))
* **lower:** peel shared Expand/Reshape views in Coded picked matmuls ([#1283](https://github.com/kindlingai/tessera/issues/1283)) ([4a442e3](https://github.com/kindlingai/tessera/commit/4a442e3c78fff62465578fc4470a63a35ddd17d3))
* **metal-attention:** support bf16 KV cache in flash_sunk_metal ([#1284](https://github.com/kindlingai/tessera/issues/1284)) ([17991a1](https://github.com/kindlingai/tessera/commit/17991a17f2bb35c7f181bf044a8324948d80e587))

## [0.4.12](https://github.com/kindlingai/tessera/compare/v0.4.11...v0.4.12) (2026-11-30)


### Features

* **cli:** print HELP.md when run with no arguments ([#1266](https://github.com/kindlingai/tessera/issues/1266)) ([6dc29b7](https://github.com/kindlingai/tessera/commit/6dc29b75a42ff9dcb70fbabc71fd3df21d7ddecb))
* **models,hooks,speculate:** add Hy4 DFly2 drafter model, tap hooks, and runtime ([#1236](https://github.com/kindlingai/tessera/issues/1236)) ([2efee25](https://github.com/kindlingai/tessera/commit/2efee253a1952fe2613370f28229b8c30a78943f))
* **models:** wire Inkling-2 virtual taps and DFlash2 after_correction/valid_vocab ([#1099](https://github.com/kindlingai/tessera/issues/1099)) ([6b5f6b7](https://github.com/kindlingai/tessera/commit/6b5f6b77dc6306ecea4cdaf96d98c01d44e90fb8))
* **speculate,engine:** support multi-slot stateful BatchDFlash ([#1265](https://github.com/kindlingai/tessera/issues/1265)) ([b0991f6](https://github.com/kindlingai/tessera/commit/b0991f673f1d1f24a71e10d63c9db068c06ac7ad))


### Bug Fixes

* **chat,serve:** keep GLM-5.3 vision replies out of thinking blocks ([#1275](https://github.com/kindlingai/tessera/issues/1275)) ([745c22f](https://github.com/kindlingai/tessera/commit/745c22f238a4d650bfa918d36348088235602cc5))
* **progress:** show nested compile counter under picking a command... ([#1271](https://github.com/kindlingai/tessera/issues/1271)) ([35c970b](https://github.com/kindlingai/tessera/commit/35c970b172dd36975b72fa11724cee7619af892f))
* **serve:** apply --weight-dtype weight repack on speculative draft/MTP paths ([#1268](https://github.com/kindlingai/tessera/issues/1268)) ([b34062e](https://github.com/kindlingai/tessera/commit/b34062ee3a653a685cb59bdfe0043538f02382fb))


### Performance

* **attention:** parallelize conv_span_cuda state scan and skip output on commit ([#1264](https://github.com/kindlingai/tessera/issues/1264)) ([07196f2](https://github.com/kindlingai/tessera/commit/07196f2da0649c8d271fa7e0ce7d151fd3f05224))
* **device-linear:** add bm=8 grouped decode/verify and shared PickGroup in CUDA picked_trellis ([#1267](https://github.com/kindlingai/tessera/issues/1267)) ([1b6c17b](https://github.com/kindlingai/tessera/commit/1b6c17b98d8581f45b8fe8b78c9b86476af728d3))
* **device-linear:** fuse activation epilogue in MXFP8/INT4 GEMV and skip small F32 matmuls ([#1235](https://github.com/kindlingai/tessera/issues/1235)) ([78f01f8](https://github.com/kindlingai/tessera/commit/78f01f88704eb626b6576019d12ef3161684e961))
* **device-linear:** pipeline CUDA BF16 MMA prefill GEMM with ldmatrix and 64x128 tile ([#1269](https://github.com/kindlingai/tessera/issues/1269)) ([4b4e0dd](https://github.com/kindlingai/tessera/commit/4b4e0dd02244c5ab82741cf6a9f7274b3082ec5a))
* **device-rules:** native FP8 E4M3 MMA and 16B async staging in cuda_sunk ([#1276](https://github.com/kindlingai/tessera/issues/1276)) ([35be3e7](https://github.com/kindlingai/tessera/commit/35be3e78468364866c2238f1e62dffbb8198cc96))
* **device-rules:** optimize CUDA flash_sunk_cuda prefill tiling and async staging ([#1261](https://github.com/kindlingai/tessera/issues/1261)) ([822f345](https://github.com/kindlingai/tessera/commit/822f34532f1acdbab0131b76abb549f8a3d53132))
* **device-rules:** route CUDA multi-slot verify attention (M&lt;=64) to split-K decode kernel ([#1272](https://github.com/kindlingai/tessera/issues/1272)) ([ede2240](https://github.com/kindlingai/tessera/commit/ede224096674ea523006c762e36e3a734e4e881c))
* **engine:** compile a plan's kernels in parallel ([#1238](https://github.com/kindlingai/tessera/issues/1238)) ([049ec78](https://github.com/kindlingai/tessera/commit/049ec781ae8f6310d9ad55dc2aee2b8964ca8feb))
* **metal:** cache compiled kernels on disk ([#1270](https://github.com/kindlingai/tessera/issues/1270)) ([1f8ac95](https://github.com/kindlingai/tessera/commit/1f8ac9595ebf917e64d0a3aefcff29a659a78d40))
* **settings:** raise default own_rows threshold from 16 to 64 ([#1273](https://github.com/kindlingai/tessera/issues/1273)) ([7799edf](https://github.com/kindlingai/tessera/commit/7799edf46e7f7d50945fa1a04ab50025f97c9440))
* **speculate,serve:** warm M=5,7,12 decode plans, grow BatchDFlash KV, and allow k=0 with cond ([#1260](https://github.com/kindlingai/tessera/issues/1260)) ([f24ff73](https://github.com/kindlingai/tessera/commit/f24ff738524d2708d7e495980768f951b0394d4a))

## [0.4.11](https://github.com/kindlingai/tessera/compare/v0.4.10...v0.4.11) (2026-11-30)


### Features

* **bundle,serve:** add --weight-dtype mxfp8 load-time repacking ([#1199](https://github.com/kindlingai/tessera/issues/1199)) ([0826a9c](https://github.com/kindlingai/tessera/commit/0826a9ca9e6350c855d77a15e2872a238a3a17f5))
* **bundle:** discover and load GLM-5.3 vision sidecar checkpoints ([#1242](https://github.com/kindlingai/tessera/issues/1242)) ([c23dab0](https://github.com/kindlingai/tessera/commit/c23dab02e4f92860d118c03ce327256d19a881a1))
* **chat:** add multimodal image sentinel fallback ([#1233](https://github.com/kindlingai/tessera/issues/1233)) ([6c5136e](https://github.com/kindlingai/tessera/commit/6c5136e22807a2146e4ad23e3a64f832ab951088))
* **engine:** broadcast slot visual prompts across TP ranks ([#1226](https://github.com/kindlingai/tessera/issues/1226)) ([ba76e84](https://github.com/kindlingai/tessera/commit/ba76e84851d8ffd0190a9a092de067fabd278a43))
* **engine:** count only compiled kernels in build progress ([#1214](https://github.com/kindlingai/tessera/issues/1214)) ([a5f202d](https://github.com/kindlingai/tessera/commit/a5f202d7d823b239353cdec13a7deec76e7a846c))
* **install:** add a tessera command beside tesserax ([#1210](https://github.com/kindlingai/tessera/issues/1210)) ([0214159](https://github.com/kindlingai/tessera/commit/0214159e415d837d9b902031a107dd6a587b2520))
* **models:** add GLM-5.3 vision tower graph ([#1231](https://github.com/kindlingai/tessera/issues/1231)) ([18754a0](https://github.com/kindlingai/tessera/commit/18754a05b63e3017a26cb1f55314de1b37058f73))
* **models:** add multimodal visual splice ports to MLA ([#1229](https://github.com/kindlingai/tessera/issues/1229)) ([635eadc](https://github.com/kindlingai/tessera/commit/635eadc94f86a48220bf190ba655eb53e19079c7))
* **serve:** support image blocks on Anthropic /v1/messages ([#1243](https://github.com/kindlingai/tessera/issues/1243)) ([53f6f2e](https://github.com/kindlingai/tessera/commit/53f6f2eaa9ee99636c380ef2ac77e0abbb6b65d7))
* **serve:** wire GLM-5.3 VisionTower, sentinel rendering, and /v1/models metadata ([#1256](https://github.com/kindlingai/tessera/issues/1256)) ([5988f1e](https://github.com/kindlingai/tessera/commit/5988f1e01234ba59a05fde0fbdb64d7f6f8a5b85))
* **tasks:** add GLM-5.3 image processor and patch packer ([#1239](https://github.com/kindlingai/tessera/issues/1239)) ([75e0e77](https://github.com/kindlingai/tessera/commit/75e0e772bdf5e3976ddabc3e8f908d37c5b8c1e2))


### Bug Fixes

* **attention,device-rules:** cost portable group index by its traffic ([#1196](https://github.com/kindlingai/tessera/issues/1196)) ([c37e262](https://github.com/kindlingai/tessera/commit/c37e262fff59b4afc94eb2c80c1a64f6565f4935))
* **engine:** isolate KV prefix cache for visual prompts ([#1224](https://github.com/kindlingai/tessera/issues/1224)) ([45ec20b](https://github.com/kindlingai/tessera/commit/45ec20b4fee29828997624576804fab4de168272))
* **lower:** keep ranked plans single-zone and price peer GPU zones consistently ([#1189](https://github.com/kindlingai/tessera/issues/1189)) ([b590692](https://github.com/kindlingai/tessera/commit/b590692c6190ba24fc308e981d41a1a6ec98b557))
* **lower:** solve cover bottom-up to remove stack overflow on deep graphs ([#1088](https://github.com/kindlingai/tessera/issues/1088)) ([1877973](https://github.com/kindlingai/tessera/commit/1877973a9ba3dda5a8e48294588b8793252f4443))


### Performance

* **arx,run:** fuse AllReduce with adjacent AddRmsNorm into one_norm ([#1202](https://github.com/kindlingai/tessera/issues/1202)) ([da3718b](https://github.com/kindlingai/tessera/commit/da3718b579cced934c7c6aa422d9c03e6917bc86))
* **arx:** use single-lane inline tail for small all_gather and gather_rows ([#1225](https://github.com/kindlingai/tessera/issues/1225)) ([1b65845](https://github.com/kindlingai/tessera/commit/1b65845910b02b487958bceeb84992c6fa34ef02))
* **attention:** add vectorized CUDA conv_span_cuda kernel ([#1259](https://github.com/kindlingai/tessera/issues/1259)) ([be5a64a](https://github.com/kindlingai/tessera/commit/be5a64aec3d2dff3f6380b42d01093352e26d54a))
* **bundle:** quantize eligible MTP and DFlash draft lm_head weights to int4_g32 ([#1195](https://github.com/kindlingai/tessera/issues/1195)) ([1ba0bb9](https://github.com/kindlingai/tessera/commit/1ba0bb9d89b9fd648350c0ea8ec127a09d6bd9d9))
* **codegen:** add fast native HIP intrinsics for f16, e4m3, e2m1, and exp ([#1073](https://github.com/kindlingai/tessera/issues/1073)) ([dacdb1d](https://github.com/kindlingai/tessera/commit/dacdb1d8da22ef7cf956d9208425a6bec02f04d4))
* **comm,arx:** isolate proxy core, inline RDMA tail, and skip non-leader flag polls ([#1192](https://github.com/kindlingai/tessera/issues/1192)) ([6f52fd7](https://github.com/kindlingai/tessera/commit/6f52fd7b57daff54c954599372afd171645e0aef))
* **cuda,bundle:** support K%256 MXFP8 GEMV, MM, and MX8 ([#1257](https://github.com/kindlingai/tessera/issues/1257)) ([d0d9da2](https://github.com/kindlingai/tessera/commit/d0d9da27f2a5f39bd3054862b454efe46155c1bc))
* **cuda:** add TrellisMix picked trellis and Inkling-2 fusions ([#1206](https://github.com/kindlingai/tessera/issues/1206)) ([1a490c9](https://github.com/kindlingai/tessera/commit/1a490c961549ecc9e6604463ffd1df101cd39ce3))
* **device-linear:** add CUDA grouped Tensor-Core MoE prefill ([#1193](https://github.com/kindlingai/tessera/issues/1193)) ([664fa72](https://github.com/kindlingai/tessera/commit/664fa727b25ffa5e93e172bd5d9c1baaafb31598))
* **device-linear:** add fused split-K to fast_mm_mxfp8_multi ([#1245](https://github.com/kindlingai/tessera/issues/1245)) ([daa46be](https://github.com/kindlingai/tessera/commit/daa46be2a6ef38d6dcaead152acf72020bc74302))
* **device-linear:** fuse sibling MXFP8 projections sharing one activation ([#1222](https://github.com/kindlingai/tessera/issues/1222)) ([d236c45](https://github.com/kindlingai/tessera/commit/d236c45d7f1f21c3c884c7c225e8eabc76539575))
* **device-linear:** fuse softcap and softcapped SwiGLU in CUDA picked_trellis ([#1253](https://github.com/kindlingai/tessera/issues/1253)) ([f7c485e](https://github.com/kindlingai/tessera/commit/f7c485ec0ee9f6a4357deee0aa5daa7cbec0d3e5))
* **device-linear:** fuse split-K MXFP8 reduction and drop L2 evict on unaligned chunks ([#1186](https://github.com/kindlingai/tessera/issues/1186)) ([cef97dd](https://github.com/kindlingai/tessera/commit/cef97dda8c0d19cda46c90a96a155be231f08ea4))
* **device-linear:** stream int4_g32 GEMM with fg_ld_nc4 512-K chunks and r8 split ([#1200](https://github.com/kindlingai/tessera/issues/1200)) ([2cffbcb](https://github.com/kindlingai/tessera/commit/2cffbcbe888804ebcfebf3d53e85fdfa986cc941))
* **device-linear:** support K multiples of 512 in fast_gemv_mxfp8 ([#1198](https://github.com/kindlingai/tessera/issues/1198)) ([a678ad5](https://github.com/kindlingai/tessera/commit/a678ad50c06784888a4437a231c0b69d0ccb9e7b))
* **device-rules:** add CUDA BF16 MMA flash_sunk_cuda ragged prefill ([#1246](https://github.com/kindlingai/tessera/issues/1246)) ([4484f2c](https://github.com/kindlingai/tessera/commit/4484f2c3c66e533b28ab0ee8ddf2799033d08098))
* **device-rules:** add fp8 kv and shared-kv verify to decode attention ([#1258](https://github.com/kindlingai/tessera/issues/1258)) ([72d3c66](https://github.com/kindlingai/tessera/commit/72d3c66c763a08e6bd72235bbe6ce481da481500))
* **device-rules:** add fused wave32 ROCm dual-RMS concat and cross-pass gate kernels ([#1074](https://github.com/kindlingai/tessera/issues/1074)) ([04ba79d](https://github.com/kindlingai/tessera/commit/04ba79dce92055f92e07bccf4615a7d6539798a0))
* **graph,models:** shard GDN (DeltaNet) across TP ranks ([#1197](https://github.com/kindlingai/tessera/issues/1197)) ([5eb6dca](https://github.com/kindlingai/tessera/commit/5eb6dca8c66556e9b081f1921c1674ca96585d9f))
* **metal-linear:** fuse small-M K-concat RMS-norm matmul in tiled_metal ([#1216](https://github.com/kindlingai/tessera/issues/1216)) ([40724cc](https://github.com/kindlingai/tessera/commit/40724cc2d92d1ee8f7d93f0aad9af6eda800ade1))
* **rocm-linear:** add expert-grouped multi-row picked trellis decode kernel ([#1089](https://github.com/kindlingai/tessera/issues/1089)) ([1d9636b](https://github.com/kindlingai/tessera/commit/1d9636b64a7908eac3f7d3b0dcb8fdc323feed4a))
* **rocm-linear:** fuse softcap and softcapped SwiGLU join into picked trellis MoE ([#1072](https://github.com/kindlingai/tessera/issues/1072)) ([b211662](https://github.com/kindlingai/tessera/commit/b211662fa80d50f42280a57164978d10cc24f750))
* **rocm-linear:** pre-rotate picked trellis prefill inputs and ping-pong wtiles ([#1075](https://github.com/kindlingai/tessera/issues/1075)) ([ec738ea](https://github.com/kindlingai/tessera/commit/ec738ea86dbdc578ebf20418cedcd72cb0e6f7f9))
* **rocm-linear:** split-K decode, BM=128 prefill, GEMV occupancy and sunk spill fixes ([#1240](https://github.com/kindlingai/tessera/issues/1240)) ([7668803](https://github.com/kindlingai/tessera/commit/7668803986a30c9e059035251b39962a22178dc6))
* **speculate:** enable DFlash confidence priors and calibrate dual selector ([#1230](https://github.com/kindlingai/tessera/issues/1230)) ([1d94866](https://github.com/kindlingai/tessera/commit/1d94866ad71bda4ebaf1dd5147a123af65bcf8a2))
* **speculate:** keep live dual taps on GPU for DFlash and MTP chaining ([#1241](https://github.com/kindlingai/tessera/issues/1241)) ([beb847b](https://github.com/kindlingai/tessera/commit/beb847bcc38e1cb4bde25533f40f54afff417ac9))

## [0.4.10](https://github.com/kindlingai/tessera/compare/v0.4.9...v0.4.10) (2026-11-29)


### Features

* **engine:** show kernel compile progress while building plans ([#1176](https://github.com/kindlingai/tessera/issues/1176)) ([26d3865](https://github.com/kindlingai/tessera/commit/26d38653e10a89b4d8c8987aa114378d2b237fb1))
* **models:** shard rotated DFlash/DFlash2 linear weights across TP ranks ([#1180](https://github.com/kindlingai/tessera/issues/1180)) ([bd997e8](https://github.com/kindlingai/tessera/commit/bd997e866f7fcf0ae9bbed975029092b7d9f8f06))
* **qwen4_exp:** shard GatedDeltaNet projections and conv1d across TP ranks ([#1181](https://github.com/kindlingai/tessera/issues/1181)) ([aa9353e](https://github.com/kindlingai/tessera/commit/aa9353e6e3ea590523331b353f692d9198c94900))


### Bug Fixes

* **cli:** keep progress lines separate and show the router step ([#1177](https://github.com/kindlingai/tessera/issues/1177)) ([db80f8a](https://github.com/kindlingai/tessera/commit/db80f8adb1b4e0c711ce93c37644e77e498a42d3))
* **gpukit:** search CUDA_HOME and toolkit target folders for NVRTC ([#1173](https://github.com/kindlingai/tessera/issues/1173)) ([81c906e](https://github.com/kindlingai/tessera/commit/81c906e421fbd73e065f9baf0719b1318ffdc1f5))


### Performance

* **cli:** skip plan warming for one-shot model loads ([#1175](https://github.com/kindlingai/tessera/issues/1175)) ([f0aa145](https://github.com/kindlingai/tessera/commit/f0aa1457a89a7d660dda3dacf4e174d326b8e27c))
* **comm,arx:** keep decode proxy awake and drop unused sys fences ([#1183](https://github.com/kindlingai/tessera/issues/1183)) ([56945a3](https://github.com/kindlingai/tessera/commit/56945a38c66d947d37f4031813f0360c7ca8f2e8))
* **device-linear:** fuse split-K trellis reduction into dtr kernels ([#1184](https://github.com/kindlingai/tessera/issues/1184)) ([8f5876c](https://github.com/kindlingai/tessera/commit/8f5876c17a824ee3a601676d060a8c8617358bde))
* **device-linear:** raise MXFP8 r8 launch bounds from 4 to 5 CTAs/SM ([#1165](https://github.com/kindlingai/tessera/issues/1165)) ([a05b074](https://github.com/kindlingai/tessera/commit/a05b0747e003cbece0dcb7e88ad14f1731291097))
* **glm53-moe:** prefetch router weights with L2 eviction and redux top-k ([#1182](https://github.com/kindlingai/tessera/issues/1182)) ([de01215](https://github.com/kindlingai/tessera/commit/de01215d9201273c463105472f6ca9c0f218c62b))
* **graph:** allow Op::Mean over non-owned axes under own_rows ([#1171](https://github.com/kindlingai/tessera/issues/1171)) ([f14fc39](https://github.com/kindlingai/tessera/commit/f14fc39568ba9863315eddac08c32e1005248e5e))
* **kernels:** tile unaligned contiguous strided views across 4x32 lanes ([#1185](https://github.com/kindlingai/tessera/issues/1185)) ([d06f944](https://github.com/kindlingai/tessera/commit/d06f94474d89fb2457e443268f82a11377ab4c92))
* **metal-linear:** fuse small-M dual-projection residual gate in tiled_metal ([#1179](https://github.com/kindlingai/tessera/issues/1179)) ([6fdbe9f](https://github.com/kindlingai/tessera/commit/6fdbe9f497436a835003b4d0f5aafc1bdd8d70c4))
* **rocm-linear:** fuse sigmoid-mul and sigmoid/tanh epilogues in rocm_gemv and rocm_mm ([#1168](https://github.com/kindlingai/tessera/issues/1168)) ([1b6fdd3](https://github.com/kindlingai/tessera/commit/1b6fdd3021eb8974bc346428bab2d4d9f335f497))
* **rocm-linear:** use native wmma_bf16 and double-buffered swizzled LDS in rocm_mm_bf16 ([#1068](https://github.com/kindlingai/tessera/issues/1068)) ([ac92728](https://github.com/kindlingai/tessera/commit/ac92728023dd2986a62a93ff12c7864cf4555839))
* **sim:** add calibrated Radeon 8060S gfx1151 chip profile and ROCm generic fit ([#1070](https://github.com/kindlingai/tessera/issues/1070)) ([2d7d11f](https://github.com/kindlingai/tessera/commit/2d7d11fa22695af1e7c6ba7190f4e1e0e9480f2a))

## [0.4.9](https://github.com/kindlingai/tessera/compare/v0.4.8...v0.4.9) (2026-11-29)


### Features

* **cli:** route model requests through the model catalog ([#1158](https://github.com/kindlingai/tessera/issues/1158)) ([b8d0133](https://github.com/kindlingai/tessera/commit/b8d013361cf67a3e38fb80e2bcde28e2713db33f))


### Bug Fixes

* **checkpoint:** harden pickle, zip, GGUF layout, and chat template loading ([#1161](https://github.com/kindlingai/tessera/issues/1161)) ([b43d3de](https://github.com/kindlingai/tessera/commit/b43d3dee3365a60241fb56b93e8298d9a79af374))
* **cli:** refuse a picked command without a terminal unless --yes ([#1156](https://github.com/kindlingai/tessera/issues/1156)) ([897d5d3](https://github.com/kindlingai/tessera/commit/897d5d38c7061293a2c9815240e4398dea522687))


### Performance

* **attention:** fuse DFlash2 grouped causal convolution into one kernel ([#1153](https://github.com/kindlingai/tessera/issues/1153)) ([f4f4004](https://github.com/kindlingai/tessera/commit/f4f4004a13517cb7bc5b4b3de892d57cb8001a0d))
* **device-rules:** add ROCm WMMA flash_sunk_rocm prefill attention with fused rel_proj ([#1063](https://github.com/kindlingai/tessera/issues/1063)) ([406c441](https://github.com/kindlingai/tessera/commit/406c441ba22e68940f5686f1dc3d884ed657c459))
* **engine:** adopt exact-tail slots in place for stateful prefix reuse ([#1164](https://github.com/kindlingai/tessera/issues/1164)) ([f2d2137](https://github.com/kindlingai/tessera/commit/f2d2137a84d76d9e297dbf66a9b92101128822aa))
* **metal-linear:** add Split-K to block_metal MMA decode ([#1162](https://github.com/kindlingai/tessera/issues/1162)) ([3d0b5de](https://github.com/kindlingai/tessera/commit/3d0b5deaeeb0d4908864e2ac3a90c66f8c4eba25))
* **rocm-linear:** add grouped-expert ROCm WMMA prefill for picked trellis MoE ([#1062](https://github.com/kindlingai/tessera/issues/1062)) ([39e0689](https://github.com/kindlingai/tessera/commit/39e0689cea2b1b7b8d682fa55fa4f5f44396fa2c))

## [0.4.8](https://github.com/kindlingai/tessera/compare/v0.4.7...v0.4.8) (2026-11-29)


### Features

* **cli:** add a machine command that the default model can call ([#1115](https://github.com/kindlingai/tessera/issues/1115)) ([d273f1d](https://github.com/kindlingai/tessera/commit/d273f1de03f5adda68a85f6e4c7ddc04260ddaf9))
* **cli:** let the default mode set knobs such as TESSERA_PROFILE ([#1112](https://github.com/kindlingai/tessera/issues/1112)) ([5baa312](https://github.com/kindlingai/tessera/commit/5baa312e050b79094c668494cc59ec44060cb7f0))
* **hy4:** native vision tower, 3D adjacent M-RoPE, and OpenAI image_url support ([#1105](https://github.com/kindlingai/tessera/issues/1105)) ([6025af3](https://github.com/kindlingai/tessera/commit/6025af3a07799edbef40f57df02604b69796d247))
* **moe:** support static 2D TP x EP sharding via --moe tp&lt;n&gt; ([#1126](https://github.com/kindlingai/tessera/issues/1126)) ([cdb49cf](https://github.com/kindlingai/tessera/commit/cdb49cf50b358709d0c04ed99969570cc4a6e96c))


### Bug Fixes

* **graph:** shard attention and shared MLP cleanly across TP ranks ([#1125](https://github.com/kindlingai/tessera/issues/1125)) ([295d1c8](https://github.com/kindlingai/tessera/commit/295d1c83c3848e686ba07bd9b18c0b3ac15cd980))
* **metal-attention:** store peeked state in Metal delta and conv kernels ([#1118](https://github.com/kindlingai/tessera/issues/1118)) ([fea85da](https://github.com/kindlingai/tessera/commit/fea85da7bdc834cf2c34fd2ba513743887cd77b9))
* **speculate:** stream dflash and mtp taps per prefill chunk in solo dual mode ([#1135](https://github.com/kindlingai/tessera/issues/1135)) ([554637f](https://github.com/kindlingai/tessera/commit/554637f9829e947e1474ed71ca780050cbe2dac9))


### Performance

* **arx:** single-lane and single-CTA fast path for small decode sums ([#1127](https://github.com/kindlingai/tessera/issues/1127)) ([47e715b](https://github.com/kindlingai/tessera/commit/47e715b83a47e2944152eab95e9335451629493f))
* **device-linear:** add multi-row ROCm BF16 GEMV and narrow-N split-K ([#1054](https://github.com/kindlingai/tessera/issues/1054)) ([37f775e](https://github.com/kindlingai/tessera/commit/37f775e51b6d1811daca076f3c97992aecf9904f))
* **device-linear:** avoid redundant split-K on wide decode mxfp8 matmuls ([#1130](https://github.com/kindlingai/tessera/issues/1130)) ([828c9b5](https://github.com/kindlingai/tessera/commit/828c9b5864c43f6c5ca65b8d06a1ff786875817c))
* **device-linear:** coalesce 512B/row BF16 small-batch matmul with L2 evict_first ([#1137](https://github.com/kindlingai/tessera/issues/1137)) ([0296125](https://github.com/kindlingai/tessera/commit/0296125c1aa631628d545b54430f6d79f3185de8))
* **device-linear:** coalesce BF16 stacked lanes and use evict_first in stacked wide ([#1142](https://github.com/kindlingai/tessera/issues/1142)) ([77dd632](https://github.com/kindlingai/tessera/commit/77dd6325bcc2709a1ff13e4f9a241d2de17e05ae))
* **device-linear:** keep split-K on deep-K decode trellis matmuls ([#1144](https://github.com/kindlingai/tessera/issues/1144)) ([7cf45df](https://github.com/kindlingai/tessera/commit/7cf45dffcf8eb64f7ab48b0fa726012b911f8a7c))
* **device-linear:** skip redundant split-K on wide decode trellis matmuls ([#1141](https://github.com/kindlingai/tessera/issues/1141)) ([cd2b55e](https://github.com/kindlingai/tessera/commit/cd2b55e2556d90230d57e8c5ca37c5f8c6492c73))
* **device-linear:** spread MXFP8 chunk-tail loads across all four warps ([#1139](https://github.com/kindlingai/tessera/issues/1139)) ([4f03d96](https://github.com/kindlingai/tessera/commit/4f03d96b2cac0d20bbf5c9edfc8343c2bd59dac5))
* **device-linear:** unlock fast_mm_bf16 for arbitrary N &gt;= 1 ([#1122](https://github.com/kindlingai/tessera/issues/1122)) ([04f8b29](https://github.com/kindlingai/tessera/commit/04f8b2909337575b1dae2273889b49db6952570a))
* **device-rules:** add fused ROCm attn_res depth-attention kernel ([#1060](https://github.com/kindlingai/tessera/issues/1060)) ([5db28b7](https://github.com/kindlingai/tessera/commit/5db28b7f12a165012201711da9c88b05e79281bd))
* **device-rules:** add split-K GQA-shared ROCm decode attention with fused rel_proj ([#1059](https://github.com/kindlingai/tessera/issues/1059)) ([eea9a4f](https://github.com/kindlingai/tessera/commit/eea9a4f754f73dd425775cc891b5c589c5bffc9c))
* **dflash:** online EKF step-cost and batch adaptive draft allocation ([#1102](https://github.com/kindlingai/tessera/issues/1102)) ([ce12d19](https://github.com/kindlingai/tessera/commit/ce12d1989d1149ba732eb926818f1b159cad6d7b))
* **engine,serve:** raise context_bucket floor to 2048 and warm adaptive decode widths ([#1151](https://github.com/kindlingai/tessera/issues/1151)) ([ecfda97](https://github.com/kindlingai/tessera/commit/ecfda97ae81a34f63776d9d63c9d150e7f07b079))
* **engine:** cache prefill head preference and share tapped plans ([#1109](https://github.com/kindlingai/tessera/issues/1109)) ([616539f](https://github.com/kindlingai/tessera/commit/616539faa4e7d1fa79e803d396571461adce1e5a))
* **engine:** parallelize PleStore miss reads and profile engine: ple ([#1124](https://github.com/kindlingai/tessera/issues/1124)) ([70e73bb](https://github.com/kindlingai/tessera/commit/70e73bb74cbf13bbdff56acde7e0900baa7b8030))
* **glm53-moe:** cap TP ns2 at 16/12 to avoid L2 gpart pressure at M=5..8 ([#1132](https://github.com/kindlingai/tessera/issues/1132)) ([705dc07](https://github.com/kindlingai/tessera/commit/705dc0766fa48082cbbd8f2fd3d22a7e24d31a48))
* **glm53-moe:** eliminate register spill in 8-row decode router ([#1143](https://github.com/kindlingai/tessera/issues/1143)) ([de14209](https://github.com/kindlingai/tessera/commit/de142090dedf7183be52f61f9c9a2e5426bdd596))
* **glm53-moe:** extend route_gemv to 8 rows and scale fc1/fc2 splits for TP ([#1129](https://github.com/kindlingai/tessera/issues/1129)) ([f2fafee](https://github.com/kindlingai/tessera/commit/f2fafeee7be8a0a6ecc30c7785ff8f3097e9ffbe))
* **gpukit,serve:** cache native CUDA CUBINs on disk and add --kernel-cache flag ([#1148](https://github.com/kindlingai/tessera/issues/1148)) ([f05ac5a](https://github.com/kindlingai/tessera/commit/f05ac5a1614be16d5d6b1d8e5fb738c4771f4ad7))
* **kernels:** coalesced warp-per-chunk peaks_chunk for wide argmax and top-k ([#1136](https://github.com/kindlingai/tessera/issues/1136)) ([4e7df28](https://github.com/kindlingai/tessera/commit/4e7df2813add85821fd8e8bdaf4e4fa263ff6362))
* **kernels:** enable lane_softmax and block_softmax on CUDA ([#1121](https://github.com/kindlingai/tessera/issues/1121)) ([b61bf3d](https://github.com/kindlingai/tessera/commit/b61bf3dfb630763e552be0134cfb435d33aafcc6))
* **lower,linear:** fuse EP-sharded rotated trellis MoE ([#1123](https://github.com/kindlingai/tessera/issues/1123)) ([d6222a4](https://github.com/kindlingai/tessera/commit/d6222a40b785496cd805026eb0e0eeff375cbb3b))
* **metal-linear:** add 16x32 small-M MMA tile in mm_metal ([#1149](https://github.com/kindlingai/tessera/issues/1149)) ([edca969](https://github.com/kindlingai/tessera/commit/edca96918251e1d05e6429ed40d58f9faa0e19cd))
* **metal-linear:** add 8x64x64 small-M BF16 MMA tile in tiled_metal ([#1147](https://github.com/kindlingai/tessera/issues/1147)) ([7b7071d](https://github.com/kindlingai/tessera/commit/7b7071d175994ab42d06e1bee3875ebf9a692656))
* **metal-linear:** add expert-grouped multi-row picked trellis decode ([#1138](https://github.com/kindlingai/tessera/issues/1138)) ([8fd4b5d](https://github.com/kindlingai/tessera/commit/8fd4b5d8c65e8465f22655467a22b41ec8cf1c57))
* **metal-linear:** extend lanes_metal to multi-row decode (m=2..8) ([#1145](https://github.com/kindlingai/tessera/issues/1145)) ([5833b51](https://github.com/kindlingai/tessera/commit/5833b5101d84127a9bd00465d6ec652fa5acc27d))
* **metal-linear:** pipeline and transpose picked trellis Metal prefill MMA ([#1108](https://github.com/kindlingai/tessera/issues/1108)) ([59a9f93](https://github.com/kindlingai/tessera/commit/59a9f9344a039f000ec58879fbb362679f2863c8))
* **run-device:** O(1) cached-plan switch when held buffer generation matches ([#1133](https://github.com/kindlingai/tessera/issues/1133)) ([30429b7](https://github.com/kindlingai/tessera/commit/30429b792ad3d74b77b90edfd885fe5b87444c7b))
* **trellis:** use L2::evict_first for streaming decode weight loads ([#1140](https://github.com/kindlingai/tessera/issues/1140)) ([ca0fb06](https://github.com/kindlingai/tessera/commit/ca0fb06841225c89f4226c32f64dc2c366221afa))

## [0.4.7](https://github.com/kindlingai/tessera/compare/v0.4.6...v0.4.7) (2026-11-29)


### Features

* **attention,kv,run:** enable TIER_HOST for non-sparse GQA and codegen attention ([#1079](https://github.com/kindlingai/tessera/issues/1079)) ([acdf19b](https://github.com/kindlingai/tessera/commit/acdf19bf0e1e296566b961ae4e9262488dafe75d))
* **cli,settings:** export env vars in tesserax --cli-json ([#1056](https://github.com/kindlingai/tessera/issues/1056)) ([13b5227](https://github.com/kindlingai/tessera/commit/13b52273fe494eee210ca4a3dc9258f1efd01dd7))
* **cli:** list supported models and tested weights ([#1043](https://github.com/kindlingai/tessera/issues/1043)) ([87423bd](https://github.com/kindlingai/tessera/commit/87423bd36ac2ac9a2f13bebc7b7b5a6d8104865f))
* **engine,bundle,hy4:** multi-table per-row-scaled PLE/Engram store and runnable Hy4-flash ([#1067](https://github.com/kindlingai/tessera/issues/1067)) ([94c3f02](https://github.com/kindlingai/tessera/commit/94c3f02218736eb40ac9228764d0f5e07ce5f072))
* **engine,serve:** add Metal MTP cost model and confidence-seeded adaptive SpecLen ([#992](https://github.com/kindlingai/tessera/issues/992)) ([a672c86](https://github.com/kindlingai/tessera/commit/a672c86158204cd2d5ffd4fe1674e50ca591feb3))
* **hy4:** add 4-token compressed group DSA sparse indexer ([#1094](https://github.com/kindlingai/tessera/issues/1094)) ([f921fe4](https://github.com/kindlingai/tessera/commit/f921fe4862118926ec3dd557ebf34c7e95572b45))


### Bug Fixes

* **bundle:** support inkling2 chat template tojson kwargs and tool-call parsing ([#1047](https://github.com/kindlingai/tessera/issues/1047)) ([d0d30c2](https://github.com/kindlingai/tessera/commit/d0d30c24eb5d2cac7f018122f397cb6373f84547))
* **chat:** close open think block when enable_thinking is false ([#1098](https://github.com/kindlingai/tessera/issues/1098)) ([f776c47](https://github.com/kindlingai/tessera/commit/f776c47a1aab646d3396b764970ab70a8aa7c973))
* **lower:** load heavy weights as bf16 on the host ([#1087](https://github.com/kindlingai/tessera/issues/1087)) ([925903e](https://github.com/kindlingai/tessera/commit/925903ee8fedb37079d82f589a80696df1ababcd))
* **serve:** boot by default when lowering falls off the fast path ([#1103](https://github.com/kindlingai/tessera/issues/1103)) ([9188239](https://github.com/kindlingai/tessera/commit/918823992c62f280d0075334cc0d9b5ec95a0691))
* **serve:** name worker threads and fail fast with 500 on worker panic ([#1039](https://github.com/kindlingai/tessera/issues/1039)) ([1d2e2ee](https://github.com/kindlingai/tessera/commit/1d2e2ee5ccaa6e08a8e4bdcded410ec262f0f42e))
* **serve:** report boot sub-phases and log ready state ([#1038](https://github.com/kindlingai/tessera/issues/1038)) ([6ba03c8](https://github.com/kindlingai/tessera/commit/6ba03c883a961f0d257c326c9972b92c18c9e99d))


### Performance

* **arx:** overlap local-rank copy with RDMA wait in gather and allgather ([#1052](https://github.com/kindlingai/tessera/issues/1052)) ([26fda02](https://github.com/kindlingai/tessera/commit/26fda02cff0faa524fd93fcadae90ec185b912f9))
* **attend:** pipeline MXFP8 Lightning Indexer and remove BF16 spill ([#1097](https://github.com/kindlingai/tessera/issues/1097)) ([9efbbc6](https://github.com/kindlingai/tessera/commit/9efbbc6d9228361fc7ceb3969ae60eafd5ed7480))
* **bundle:** stream Thinc msgpack models zero-copy, eliminate weight clones, and use fastmod in spaCy ([#1020](https://github.com/kindlingai/tessera/issues/1020)) ([ebe747b](https://github.com/kindlingai/tessera/commit/ebe747bdb160060aeed0d67f71f43f440965af4e))
* **device-grid:** pipeline P2P gather_rows and reduce_scatter over shift ring ([#1057](https://github.com/kindlingai/tessera/issues/1057)) ([ff2cc76](https://github.com/kindlingai/tessera/commit/ff2cc7685de8792a4deea0feb2ae4e2d5474005e))
* **device-linear:** add native ROCm picked trellis MoE kernel for uniform and mixed pmcgx ([#1048](https://github.com/kindlingai/tessera/issues/1048)) ([ef4fba0](https://github.com/kindlingai/tessera/commit/ef4fba0ecf8e9b0b33b371b6bccbf55c15e64a17))
* **device-linear:** coalesce small-batch MXFP8 loads with evict-first and SM120 mma_mx8 ([#1045](https://github.com/kindlingai/tessera/issues/1045)) ([a02d426](https://github.com/kindlingai/tessera/commit/a02d426295671f660013d455a4ab3be84f723bc9))
* **dflash:** batch drafter.run_taps across active slots in BatchDFlash ([#1078](https://github.com/kindlingai/tessera/issues/1078)) ([7549d74](https://github.com/kindlingai/tessera/commit/7549d749f7b5712f8805825fcda4854a45942ec3))
* **engine:** skip MTP head and FFN on non-final prefill chunks ([#1071](https://github.com/kindlingai/tessera/issues/1071)) ([81b92d3](https://github.com/kindlingai/tessera/commit/81b92d391405681441de1d8e19a9f586de854cdb))
* **glm53-moe:** add low-smem glm53_route_gemv for 1..4 row decode ([#1050](https://github.com/kindlingai/tessera/issues/1050)) ([9ac767d](https://github.com/kindlingai/tessera/commit/9ac767d84e94bd1ad349e8e2e674052466901863))
* **metal-attention:** add FlashDecoding batched-query GQA=6 MMA decode ([#986](https://github.com/kindlingai/tessera/issues/986)) ([c89fe6a](https://github.com/kindlingai/tessera/commit/c89fe6a95ce7afed7e3608e607ccb13383e9b88b))
* **metal-linear:** fuse dual-projection residual gate in TiledMetalGate2 ([#1051](https://github.com/kindlingai/tessera/issues/1051)) ([965be10](https://github.com/kindlingai/tessera/commit/965be1076b82b7f7874b038f6a1f32025daf92fa))
* **metal-linear:** fuse K-concat and K-concat RMS matmul in TiledMetalCat ([#1065](https://github.com/kindlingai/tessera/issues/1065)) ([e24e3c9](https://github.com/kindlingai/tessera/commit/e24e3c997d5466258d8c1b7acd2ee3f008b6ed30))

## [0.4.6](https://github.com/kindlingai/tessera/compare/v0.4.5...v0.4.6) (2026-11-29)


### Features

* add Qwen3-VL-Embedding models, bundle and embedding requests ([#930](https://github.com/kindlingai/tessera/issues/930)) ([3702156](https://github.com/kindlingai/tessera/commit/3702156da5444b731e8e874ff26cd2fffe5fbf0c))
* **bundle:** register granite dense decoder architecture ([#846](https://github.com/kindlingai/tessera/issues/846)) ([b221b75](https://github.com/kindlingai/tessera/commit/b221b759208a3d10474785cf183dcef6581f869c))
* **checkpoint:** support BF16 tensors in GGUF reader ([#890](https://github.com/kindlingai/tessera/issues/890)) ([3a8d4c6](https://github.com/kindlingai/tessera/commit/3a8d4c61a87a481d23acd3a80fa2eb07684b5d19))
* **checkpoint:** support EXLR8 v4 group-quantized and split-manifest weights ([#878](https://github.com/kindlingai/tessera/issues/878)) ([dd1c920](https://github.com/kindlingai/tessera/commit/dd1c9208525fa1968f443da554ca33e2c0a879fe))
* **checkpoint:** support NVIDIA ModelOpt NVFP4 and mixed-precision weights ([#876](https://github.com/kindlingai/tessera/issues/876)) ([6e33b87](https://github.com/kindlingai/tessera/commit/6e33b8736ffe9e18fbaed5e5bf4e53003529718b))
* **cli:** add offline CUDA kernel verifier and pinpoint WASM offer errors ([#807](https://github.com/kindlingai/tessera/issues/807)) ([d13c1f8](https://github.com/kindlingai/tessera/commit/d13c1f82c3a34d49a737613a0c7b8c4d935fda1d))
* **cli:** export the command tree as cli.json ([#816](https://github.com/kindlingai/tessera/issues/816)) ([cb161c1](https://github.com/kindlingai/tessera/commit/cb161c104baecac6d5059220733e35668224b9f3))
* **device-linear,device,linear:** add native bf16 activation outputs and epilogue inputs ([#845](https://github.com/kindlingai/tessera/issues/845)) ([106141e](https://github.com/kindlingai/tessera/commit/106141e2693f42b1891b3615abdc3ae7cffea478))
* **device-linear:** add CUDA bf64/bf128, trellis prefill split-K, and ViT epilogues ([#971](https://github.com/kindlingai/tessera/issues/971)) ([4b578a4](https://github.com/kindlingai/tessera/commit/4b578a4231dcdc19fe7c473e199d6e401ab9911a))
* **device,kernels,linear:** add native bf16 edges to attention, indexer, and row kernels ([#858](https://github.com/kindlingai/tessera/issues/858)) ([ea1787d](https://github.com/kindlingai/tessera/commit/ea1787d57ce397c29bd2e526d4f1886ac804d4bb))
* **engine:** hand finished profiles to a sink ([#791](https://github.com/kindlingai/tessera/issues/791)) ([53ca014](https://github.com/kindlingai/tessera/commit/53ca014877772b9c7a9b37e80bb373fae32fefad))
* **engine:** lower an engine's graph under another recipe ([#790](https://github.com/kindlingai/tessera/issues/790)) ([afed45d](https://github.com/kindlingai/tessera/commit/afed45dfe0ec7a930c39ea74d721a115b504eebb))
* **gpukit,settings:** enable Metal pins, GPU addresses, and host registration ([#1026](https://github.com/kindlingai/tessera/issues/1026)) ([37249e5](https://github.com/kindlingai/tessera/commit/37249e5ee328f174b1b1701382d9c9bda6ce610a))
* **gpukit:** implement Device::pin, unpin, and unified on Metal ([#884](https://github.com/kindlingai/tessera/issues/884)) ([be864ba](https://github.com/kindlingai/tessera/commit/be864ba2fb1c82c2ed6f9b76631b2d4bb2b6abeb))
* **ir:** add exact GELU, packed attention, M-RoPE and their kernels ([#912](https://github.com/kindlingai/tessera/issues/912)) ([1a43a2a](https://github.com/kindlingai/tessera/commit/1a43a2ab8af6c1a2ec5f7780ac25b32aebbd89d8))
* **kv,lower,run,engine:** dynamically grow and shrink paged KV pools on Metal ([#989](https://github.com/kindlingai/tessera/issues/989)) ([9224656](https://github.com/kindlingai/tessera/commit/9224656bce7662fe2d436e01d5ba5a1f6f662d9e))
* **kv,run,engine:** reuse partial tail KV pages with copy-on-write ([#1013](https://github.com/kindlingai/tessera/issues/1013)) ([f5326e1](https://github.com/kindlingai/tessera/commit/f5326e1708dd508f83c24408d49ef603effcb7d3))
* **kv,run,engine:** share one host KV pool between a box's ranks ([#880](https://github.com/kindlingai/tessera/issues/880)) ([0a5bded](https://github.com/kindlingai/tessera/commit/0a5bded5c683a8f6d073774fabdb299513a13c7d))
* **lower,device-linear,device:** unify scoped dtype pins and add native bf16 activation inputs ([#839](https://github.com/kindlingai/tessera/issues/839)) ([464f401](https://github.com/kindlingai/tessera/commit/464f4010086c3756b05df4b3da7e153bea72d29d))
* **lower,device-linear:** add native mxfp8 activation edges ([#873](https://github.com/kindlingai/tessera/issues/873)) ([a5eb376](https://github.com/kindlingai/tessera/commit/a5eb37670c5b0fabd9441ffcbd771d19c59a2658))
* **lower:** add shape knobs across kernels and recipes ([#824](https://github.com/kindlingai/tessera/issues/824)) ([879662b](https://github.com/kindlingai/tessera/commit/879662b19cb4d0cfec0baab26ebc20ae071708bf))
* **lower:** pin forms and wire dtypes per graph region ([#802](https://github.com/kindlingai/tessera/issues/802)) ([d53d8d1](https://github.com/kindlingai/tessera/commit/d53d8d1007e81c8421c3a5a9c3d78d918d1c3be6))
* **lower:** report the rules and costed ways at each node ([#789](https://github.com/kindlingai/tessera/issues/789)) ([d3b7116](https://github.com/kindlingai/tessera/commit/d3b711680a19de2b3de09f3a740e7f59c402e1c7))
* **lower:** scope kernel choices to graph regions ([#788](https://github.com/kindlingai/tessera/issues/788)) ([c3a8611](https://github.com/kindlingai/tessera/commit/c3a8611c19301ce7602b15474a643c7714ace37d))
* **models,linear:** add Inkling-2-Mini mixed-width exlr8 support and Metal optimizations ([#832](https://github.com/kindlingai/tessera/issues/832)) ([a623572](https://github.com/kindlingai/tessera/commit/a623572a21018cc3cade7cbc1f471f9779262caa))
* **profile:** attribute entries and sites, auto-flush asks, and key memo on source ([#812](https://github.com/kindlingai/tessera/issues/812)) ([be6788c](https://github.com/kindlingai/tessera/commit/be6788c7e5733a3626199dfd8ba1462461df02f4))
* **publish:** add an install script for tesserax ([#1024](https://github.com/kindlingai/tessera/issues/1024)) ([365ab90](https://github.com/kindlingai/tessera/commit/365ab90021626c3c128a9f24d2c443504020c452))
* **publish:** fail CI on pub items that no workspace crate uses ([#823](https://github.com/kindlingai/tessera/issues/823)) ([5118cb5](https://github.com/kindlingai/tessera/commit/5118cb52fc12d5ac8e8e16732a2c8c523d4b0dcd))
* **run:** collect TS_MARK regions from normal kernels in TESSERA_PROFILE ([#1040](https://github.com/kindlingai/tessera/issues/1040)) ([11ad86a](https://github.com/kindlingai/tessera/commit/11ad86a65bb53aeed0ff5d49e67258b02ae0ff4f))
* **run:** let the plan schedule host copies beside compute ([#827](https://github.com/kindlingai/tessera/issues/827)) ([76d5c60](https://github.com/kindlingai/tessera/commit/76d5c6068b2aff4cf00fcb76e4feaeffd0b1a61b))
* **run:** stage cold experts for launches that read every expert ([#835](https://github.com/kindlingai/tessera/issues/835)) ([53c3ccd](https://github.com/kindlingai/tessera/commit/53c3ccde829fe7d062fca71d865146b53d71f835))
* **run:** time pager copy steps in profiles ([#844](https://github.com/kindlingai/tessera/issues/844)) ([b67f7c3](https://github.com/kindlingai/tessera/commit/b67f7c35d7dfd13e31629e029b5fd344ed4cb3ae))
* **serve:** stream tool call arguments incrementally over SSE ([#820](https://github.com/kindlingai/tessera/issues/820)) ([a01fa6e](https://github.com/kindlingai/tessera/commit/a01fa6e021004787a4ee726255a3736496c4884c))


### Bug Fixes

* **bundle,checkpoint:** add context and hints to missing weight diagnostics ([#1037](https://github.com/kindlingai/tessera/issues/1037)) ([35b0e60](https://github.com/kindlingai/tessera/commit/35b0e609f2f0d9663c9ce4df6a5a1d6088c8edca))
* **ci:** ignore skipped Protected files runs in the success gate ([#976](https://github.com/kindlingai/tessera/issues/976)) ([6a76041](https://github.com/kindlingai/tessera/commit/6a76041ea28b5301cb1b081b3c87773acc60fdda))
* **codegen:** decode packed fours before a part changes or the whole is used ([#801](https://github.com/kindlingai/tessera/issues/801)) ([3dd77b1](https://github.com/kindlingai/tessera/commit/3dd77b1ce2a67be1f4c5a556b1b0e0e327e5bf2b))
* **codegen:** zero-initialize F32x4::zero in CUDA and HIP output ([#960](https://github.com/kindlingai/tessera/issues/960)) ([bbeaa03](https://github.com/kindlingai/tessera/commit/bbeaa0302b1dc21af77041fe1fae3039033f50b9))
* **comm:** add rank, peer, and wait details to startup timeouts ([#1036](https://github.com/kindlingai/tessera/issues/1036)) ([4c9f7a0](https://github.com/kindlingai/tessera/commit/4c9f7a0191332984ce445b6859aaf80ce2bcdc95))
* **engine:** count the expert cache before staging whole weights ([#913](https://github.com/kindlingai/tessera/issues/913)) ([07681ff](https://github.com/kindlingai/tessera/commit/07681ff007c6b2acfe48321ea99bf08b91ba326b))
* **gpukit:** build attic with cuda on non-Linux hosts ([#842](https://github.com/kindlingai/tessera/issues/842)) ([29dfc00](https://github.com/kindlingai/tessera/commit/29dfc00d97b8185ff7e52ddc01ffac3cf3ea9363))
* **hooks:** warn and skip slow simcheck after one minute ([#881](https://github.com/kindlingai/tessera/issues/881)) ([15cd473](https://github.com/kindlingai/tessera/commit/15cd4737074f793f08c6a50b24568ea0c84eeb29))
* **kernels:** copy the first row into a float4 before adding rows ([#795](https://github.com/kindlingai/tessera/issues/795)) ([1fdb781](https://github.com/kindlingai/tessera/commit/1fdb78182e5c2547d94972fccd9b2becb407ee95))
* **kernels:** keep batched kernels in their own module folder ([#929](https://github.com/kindlingai/tessera/issues/929)) ([9177949](https://github.com/kindlingai/tessera/commit/9177949c9696d039e5cfd58dc3d7d2116b5e1157))
* **linear:** drop the unused Blocks re-export ([#968](https://github.com/kindlingai/tessera/issues/968)) ([0baa9b0](https://github.com/kindlingai/tessera/commit/0baa9b0d5a85a02bcfbf89f32caca2683e7d488c))
* **lower:** check zone fitness per rule way instead of across all ways ([#926](https://github.com/kindlingai/tessera/issues/926)) ([ed4d60f](https://github.com/kindlingai/tessera/commit/ed4d60f415a524bf1bd27ac64ca841636bd0bea3))
* **lower:** preserve stateful tail ops on partial Wants and skip prefill lm_head ([#813](https://github.com/kindlingai/tessera/issues/813)) ([9e3cf1d](https://github.com/kindlingai/tessera/commit/9e3cf1d3ceda917539925a2bdcdcd754bd523886))
* **run:** bound copy_from, upload_at, and mapped_slot by held span ([#1030](https://github.com/kindlingai/tessera/issues/1030)) ([b8e26fb](https://github.com/kindlingai/tessera/commit/b8e26fb9066aa1e4c2814b22db0896bea95bd415))
* **run:** end a lane-synced range on the compute lane ([#918](https://github.com/kindlingai/tessera/issues/918)) ([7f4d69d](https://github.com/kindlingai/tessera/commit/7f4d69dda6060ec27840d64300ac44f1fb80c05f))
* **run:** fix occupancy, GraphKey scoping, pause, cache and sizer ([#809](https://github.com/kindlingai/tessera/issues/809)) ([6b68208](https://github.com/kindlingai/tessera/commit/6b6820893c720f036096c4395959bdc0398afec2))
* **run:** harden offline kernel verifier stats, sessions, temp dirs, and keys ([#808](https://github.com/kindlingai/tessera/issues/808)) ([9d1b7cd](https://github.com/kindlingai/tessera/commit/9d1b7cd72ab3eb7a3a18ba9345f1d10c3b11d251))
* **run:** shrink the expert cache when a larger plan arrives ([#908](https://github.com/kindlingai/tessera/issues/908)) ([fa28162](https://github.com/kindlingai/tessera/commit/fa2816275b93c1f376cab6ae444ddad65d852178))
* **run:** stage a plan's experts once its launches read them ([#909](https://github.com/kindlingai/tessera/issues/909)) ([aa222a1](https://github.com/kindlingai/tessera/commit/aa222a18c819590a3c8bd76846f9cc4f4320d6d8))
* **serve:** recover truncated tool_calls JSON arguments ([#1005](https://github.com/kindlingai/tessera/issues/1005)) ([22b4888](https://github.com/kindlingai/tessera/commit/22b4888acfb19b73395a3627406c1f7c9d6c1aab))
* **serve:** support xml-inline tool_calls and speculative forced tool_choice ([#894](https://github.com/kindlingai/tessera/issues/894)) ([de8ea56](https://github.com/kindlingai/tessera/commit/de8ea56c74b971fafdf8cd876a0de451a5d1a052))
* **testkit:** normalize workspace root in scratch path ([#910](https://github.com/kindlingai/tessera/issues/910)) ([0e7cca1](https://github.com/kindlingai/tessera/commit/0e7cca140e6f127d476f82c425b933370c54f2cc))
* **tiers:** accept the board's own forms and trust its label setter ([#818](https://github.com/kindlingai/tessera/issues/818)) ([454ed9d](https://github.com/kindlingai/tessera/commit/454ed9d08905821eba242ae7bbd7b65cc7d3c1f7))
* **tiers:** match the app's callback path and serve on its domain ([#815](https://github.com/kindlingai/tessera/issues/815)) ([52756c5](https://github.com/kindlingai/tessera/commit/52756c5b1d951c1a33bb29a8b11dbbb8bdfda069))
* **tiers:** trim pasted secrets and show why GitHub refused a sign-in ([#817](https://github.com/kindlingai/tessera/issues/817)) ([de85067](https://github.com/kindlingai/tessera/commit/de85067b37821184411869632be272edaf3bd63d))


### Performance

* **arx,graph,run,engine:** pipeline arx gather_rows and trim MLA row gathers ([#830](https://github.com/kindlingai/tessera/issues/830)) ([0e41ccb](https://github.com/kindlingai/tessera/commit/0e41ccb3fba092e01769a8b3fd6a8e74a8f7196b))
* **arx:** remove FP8 shared-memory staging and add wired one-shot gather_rows ([#875](https://github.com/kindlingai/tessera/issues/875)) ([a702571](https://github.com/kindlingai/tessera/commit/a70257188323c0475e29d5147791aaff0d25a5e0))
* **attend:** add 64-head KV-sharing MLA kernel and keep 512-dim slice fused ([#1000](https://github.com/kindlingai/tessera/issues/1000)) ([24b32f2](https://github.com/kindlingai/tessera/commit/24b32f244b6c9db5311ebcc62e4380bb81163e26))
* **attend:** add SM120 FP8 MLA v512 and native MXFP8 Lightning Indexer ([#898](https://github.com/kindlingai/tessera/issues/898)) ([fffa821](https://github.com/kindlingai/tessera/commit/fffa82151bd7897426dac8c77cc49439b2966d20))
* **attend:** stage unique host KV rows into VRAM for sparse MLA prefill ([#1041](https://github.com/kindlingai/tessera/issues/1041)) ([c1da083](https://github.com/kindlingai/tessera/commit/c1da0832e319b9fe0dc60d59fdae055663f931a9))
* **attention:** add Metal bf16 flash_sunk, split-K decode, and per-row conv rules ([#887](https://github.com/kindlingai/tessera/issues/887)) ([f97cce5](https://github.com/kindlingai/tessera/commit/f97cce5bfbad535b902621b4aade0638763363bc))
* **attention:** add native Metal Gated DeltaNet and causal conv1d kernels ([#871](https://github.com/kindlingai/tessera/issues/871)) ([9f1bd22](https://github.com/kindlingai/tessera/commit/9f1bd2273bcda613c31338ba6cd2c69318eacd15))
* **attention:** add native Metal GQA split-K decode and FlashAttention-2 prefill ([#868](https://github.com/kindlingai/tessera/issues/868)) ([2f9200c](https://github.com/kindlingai/tessera/commit/2f9200c8f31756c4de0ab37d44da78f612a76714))
* **attention:** add native Metal grouped-Q split-K MLA attention kernels ([#903](https://github.com/kindlingai/tessera/issues/903)) ([5333557](https://github.com/kindlingai/tessera/commit/53335571cc3eb7d58d02fe9ba6cf6a6d58f8b664))
* **attention:** add native Metal simdgroup_matrix Lightning Indexer scoring kernel ([#907](https://github.com/kindlingai/tessera/issues/907)) ([b274bb6](https://github.com/kindlingai/tessera/commit/b274bb66c14ddd648ab554a6f8e30bb5bcbc8550))
* **attention:** register-cache pass-1 latent reads in mla_kv_scatter ([#921](https://github.com/kindlingai/tessera/issues/921)) ([38a1940](https://github.com/kindlingai/tessera/commit/38a19407624e8386b52fc6f9122a1b00c492c8f5))
* **attention:** vectorize rotary path and replace pow with exp in join_rope ([#944](https://github.com/kindlingai/tessera/issues/944)) ([3f65231](https://github.com/kindlingai/tessera/commit/3f65231532eed1d00c217238060c1ad9f2300a3c))
* **bundle:** eliminate per-token heap allocations and use fast hashing in spaCy Features::of ([#964](https://github.com/kindlingai/tessera/issues/964)) ([c952147](https://github.com/kindlingai/tessera/commit/c9521470eee12aa53357bf28dece4704d9f5098d))
* **bundle:** fuse direct MXFP8 block packing and fast F16 widening in repack ([#935](https://github.com/kindlingai/tessera/issues/935)) ([c58b786](https://github.com/kindlingai/tessera/commit/c58b786657e4ce1b7d5c5d6a57939e68245de521))
* **bundle:** index Overlay primary slices in a HashSet and short-circuit fallback checks ([#979](https://github.com/kindlingai/tessera/issues/979)) ([bee4841](https://github.com/kindlingai/tessera/commit/bee48415fde722fc2e8c391cc3aa45abffd496df))
* **bundle:** optimize chat template rendering, tojson ASCII escaping, and generation stripping ([#977](https://github.com/kindlingai/tessera/issues/977)) ([73cd090](https://github.com/kindlingai/tessera/commit/73cd090157027fd9ef44dc0b1bbc157581010911))
* **bundle:** stream safetensors and GGUF weights on load ([#896](https://github.com/kindlingai/tessera/issues/896)) ([f40b006](https://github.com/kindlingai/tessera/commit/f40b006763b1f13e2bd7d2b2e98bae7ef203e94a))
* **checkpoint:** accelerate FP8 weight decoding with LUT, block loops, and direct BF16 output ([#938](https://github.com/kindlingai/tessera/issues/938)) ([bf0b2f6](https://github.com/kindlingai/tessera/commit/bf0b2f672d706184b3e484e0a747594d604fc5e2))
* **checkpoint:** add contiguous direct-read fast paths to Torch loader ([#958](https://github.com/kindlingai/tessera/issues/958)) ([2932fd2](https://github.com/kindlingai/tessera/commit/2932fd24d76b647b8663ddf2b503dadbe3f600d8))
* **checkpoint:** borrow little-endian slices directly when writing safetensors ([#951](https://github.com/kindlingai/tessera/issues/951)) ([4e2b114](https://github.com/kindlingai/tessera/commit/4e2b1145308c5ca796d943af881bdb728e23fcfb))
* **checkpoint:** borrow strings, compact memo, and fuse tuple ops in pickle parser ([#954](https://github.com/kindlingai/tessera/issues/954)) ([848ab78](https://github.com/kindlingai/tessera/commit/848ab785ce2bb5995cf7490003077f0ef4c73415))
* **checkpoint:** cache Release::slices across repeated exlr8 scans ([#892](https://github.com/kindlingai/tessera/issues/892)) ([c2fc31f](https://github.com/kindlingai/tessera/commit/c2fc31f29bc7ce626c575cc33d00dd93d809d080))
* **checkpoint:** keep non-local macOS file reads single-stream sequential ([#869](https://github.com/kindlingai/tessera/issues/869)) ([b9c3a89](https://github.com/kindlingai/tessera/commit/b9c3a895ed6d5b9349060b0eccc37e06a0567325))
* **checkpoint:** parallelize BF16/F16 widening and read F32 directly in File::floats ([#933](https://github.com/kindlingai/tessera/issues/933)) ([98ca6e2](https://github.com/kindlingai/tessera/commit/98ca6e21fed210380b07b63d74b911dd123d0289))
* **checkpoint:** pre-size output buffer and eliminate temporary allocations in write_gguf ([#981](https://github.com/kindlingai/tessera/issues/981)) ([a537aae](https://github.com/kindlingai/tessera/commit/a537aae03daecadd164b09346e617e1a7a70faf3))
* **codegen:** accumulate Metal tile blocks directly in simdgroup_float8x8 ([#879](https://github.com/kindlingai/tessera/issues/879)) ([bd48331](https://github.com/kindlingai/tessera/commit/bd48331dd5546e296b0f931bc5cbf3fd2b04dc28))
* **codegen:** eliminate AST/string clones and per-load mutex locks in Body::trip ([#957](https://github.com/kindlingai/tessera/issues/957)) ([162165e](https://github.com/kindlingai/tessera/commit/162165e88ec3746692f95319bfd81197a798c2f1))
* **codegen:** rewrite AST in place in Inliner and kept::attach ([#956](https://github.com/kindlingai/tessera/issues/956)) ([57644e2](https://github.com/kindlingai/tessera/commit/57644e20dbf8991a765d31e054a25834b74008f2))
* **codegen:** use IEEE-754 bit operations in Precision::split/accumulate and avoid allocations in Terms::matmul ([#980](https://github.com/kindlingai/tessera/issues/980)) ([b830a06](https://github.com/kindlingai/tessera/commit/b830a06cdecabf7c1a4dd27e42d0ff20940df245))
* **codegen:** use native half and LUT intrinsics for narrow floats on Metal ([#853](https://github.com/kindlingai/tessera/issues/853)) ([1e94ab6](https://github.com/kindlingai/tessera/commit/1e94ab61975be60d9f829b4031dc54d6357a2689))
* **comm:** eliminate intermediate allocations and extra copies in Memory link ([#995](https://github.com/kindlingai/tessera/issues/995)) ([87c1e51](https://github.com/kindlingai/tessera/commit/87c1e51f04730cf65e292602c40376eab7f2fc88))
* **comm:** eliminate per-poll recv-buffer zeroing and redundant copies in SocketLink ([#985](https://github.com/kindlingai/tessera/issues/985)) ([4b50454](https://github.com/kindlingai/tessera/commit/4b50454d460ef67f2eeaf7397ebb7490afb2f7a6))
* **comm:** fuse rank-order summation in L1 tiles and eliminate per-rank Vec allocations in summed ([#1015](https://github.com/kindlingai/tessera/issues/1015)) ([29e92f4](https://github.com/kindlingai/tessera/commit/29e92f44b0f4f18bf61e9c92b131998937392320))
* **cpu:** compile dots_f16/dots_fp8 in JIT and enable cpu_tiled for f16/fp8 weights ([#955](https://github.com/kindlingai/tessera/issues/955)) ([43dd8a3](https://github.com/kindlingai/tessera/commit/43dd8a398e77beb4604981e88d77049e8d3e5c3e))
* **cpu:** vectorize cpu_rms_norm with SIMD mix/stage intrinsics and one thread per row ([#952](https://github.com/kindlingai/tessera/issues/952)) ([7db6edd](https://github.com/kindlingai/tessera/commit/7db6eddbb40369c5f79b8677fe84112d8072cefd))
* **device-grid:** support wire compression in P2P gather_rows ([#1008](https://github.com/kindlingai/tessera/issues/1008)) ([7dc2e4a](https://github.com/kindlingai/tessera/commit/7dc2e4a3b781fcdcf30207fa107b25ec6c978bbb))
* **device-linear:** add Tensor-Core int4_g32 matmul, tune mx8, and remove stacked spills ([#822](https://github.com/kindlingai/tessera/issues/822)) ([e1ca520](https://github.com/kindlingai/tessera/commit/e1ca52047e3d2d93764e22d0a77e4dcf4bdc13f3))
* **device-linear:** fuse norm+prep and trellis rot_out chains across CUDA and ROCm ([#990](https://github.com/kindlingai/tessera/issues/990)) ([32a4f95](https://github.com/kindlingai/tessera/commit/32a4f95fbc7fb9618af66c1010b50d2c4b928199))
* **device-linear:** stop fast_stacked from peeling MLA 576-to-512 slice ([#1012](https://github.com/kindlingai/tessera/issues/1012)) ([c179d5a](https://github.com/kindlingai/tessera/commit/c179d5a13b167bb2d16d8a9280fbbe2d0a488a70))
* **device-rules:** add split-width CUDA radix top-k for wide rows ([#1019](https://github.com/kindlingai/tessera/issues/1019)) ([0cf2f62](https://github.com/kindlingai/tessera/commit/0cf2f627441d6df5eb78ed3d9f2ea35443e0c88a))
* **device-rules:** add vectorized prefill top-k row kernel and remove mla64 fp8 spill ([#1035](https://github.com/kindlingai/tessera/issues/1035)) ([f383dd7](https://github.com/kindlingai/tessera/commit/f383dd7cda325b8966f9b00389dc55117f6637be))
* **device:** avoid per-line allocations and bulk-copy source tails in flatten ([#963](https://github.com/kindlingai/tessera/issues/963)) ([61b5012](https://github.com/kindlingai/tessera/commit/61b50127edf081f10e2eefb5d0c78c26213b7653))
* **device:** replace BTreeMap/BTreeSet tracking in Proxy with bitmask VecDeque ([#973](https://github.com/kindlingai/tessera/issues/973)) ([00d128a](https://github.com/kindlingai/tessera/commit/00d128ad892edfc3e7051aa9e9dbd9fd5d8cb947))
* **device:** replace HashMaps and per-step Vec allocations with flat pool arrays in proxy simulator ([#1018](https://github.com/kindlingai/tessera/issues/1018)) ([b687455](https://github.com/kindlingai/tessera/commit/b68745509228e4939c379a5035d84779e3844307))
* **device:** support uneven reduce_scatter in GPU P2P ([#825](https://github.com/kindlingai/tessera/issues/825)) ([8b38789](https://github.com/kindlingai/tessera/commit/8b387896ebd0a038e18ff4a7d93eeaf7203eec3e))
* **engine:** balance causal attention lengths across ranks with block-zigzag rows ([#850](https://github.com/kindlingai/tessera/issues/850)) ([0824981](https://github.com/kindlingai/tessera/commit/0824981a0ff8c649a8e6a5723d971b13a90ffd83))
* **engine:** pack multi-lane BatchDFlash prefill and interleave decode ([#785](https://github.com/kindlingai/tessera/issues/785)) ([d82dc41](https://github.com/kindlingai/tessera/commit/d82dc41b421ce6492b09db80eacbaa477ace1151))
* **eval:** replace full vocab sort in forward with O(V) block-filtered top-k selection ([#1004](https://github.com/kindlingai/tessera/issues/1004)) ([bd3d788](https://github.com/kindlingai/tessera/commit/bd3d78835edc423bb0d905b9744ad8da93a06c6e))
* **glm53-moe:** specialize fc1 and fc2 (K, BOOK) to eliminate decode spills ([#1014](https://github.com/kindlingai/tessera/issues/1014)) ([2a7b87d](https://github.com/kindlingai/tessera/commit/2a7b87d0c5f5f45fe410f7ecb615a4eb23515547))
* **gpukit,kernels:** Metal blit copy_d2d, binary-search Allocs, and fused +1 RMSNorm ([#991](https://github.com/kindlingai/tessera/issues/991)) ([7d510ca](https://github.com/kindlingai/tessera/commit/7d510caab75f35e6bf96d0c12fb224999b07ae81))
* **gpukit:** cache compiled Metal libraries and check pipeline cache first ([#942](https://github.com/kindlingai/tessera/issues/942)) ([03e998a](https://github.com/kindlingai/tessera/commit/03e998a4aa165e7dd4ec8e4e4c39d4dc56024bd7))
* **gpukit:** expand Metal includes in a single buffer using SIMD `#` scanning ([#994](https://github.com/kindlingai/tessera/issues/994)) ([d890ef2](https://github.com/kindlingai/tessera/commit/d890ef2a2e9eb363001b5a1b77be080a07ad7fa7))
* **gpukit:** record and replay Metal dispatch graphs ([#925](https://github.com/kindlingai/tessera/issues/925)) ([a5620c6](https://github.com/kindlingai/tessera/commit/a5620c6901b92b3f3903e290e8be604d57b156e0))
* **graph,lower,run,engine:** run replicated-cache attention on owned rows and compose with split_batch ([#836](https://github.com/kindlingai/tessera/issues/836)) ([b650804](https://github.com/kindlingai/tessera/commit/b650804891ccd1ad25b6eb5db4bc4e66224f11f0))
* **graph:** represent Poly with inline small monomials and sorted Vec instead of BTreeMap ([#961](https://github.com/kindlingai/tessera/issues/961)) ([a07c524](https://github.com/kindlingai/tessera/commit/a07c524b89a46b7ad2db9ffa73f482742494c45d))
* **graph:** slice replicated row input before owned Layer 0 attention ([#897](https://github.com/kindlingai/tessera/issues/897)) ([25be15e](https://github.com/kindlingai/tessera/commit/25be15e9c5e324b6a933f46f6d64e4b03d061896))
* **graph:** use bit-level arithmetic and const tables for narrow float conversions ([#939](https://github.com/kindlingai/tessera/issues/939)) ([f71712b](https://github.com/kindlingai/tessera/commit/f71712b19594f8c909c3a592501bba9229de511b))
* **graph:** verify kept slots in a single O(N + K) pass and fast-path equal shapes ([#970](https://github.com/kindlingai/tessera/issues/970)) ([825325e](https://github.com/kindlingai/tessera/commit/825325e81e4aad0eee1046989a7c25ad5f847fab))
* **graph:** verify region sealing and nesting in O(N + R log R) instead of O(R * N + R^2) ([#988](https://github.com/kindlingai/tessera/issues/988)) ([1aaf0f3](https://github.com/kindlingai/tessera/commit/1aaf0f395638e9238043c79db7885bd07edcfe82))
* **hessians:** borrow tensors zero-copy in driver, index sub_weights, and vectorize BF16 I/O ([#1021](https://github.com/kindlingai/tessera/issues/1021)) ([37beb8c](https://github.com/kindlingai/tessera/commit/37beb8c3536d50b800cb3b781ef8f04bc4522672))
* **hessians:** vectorize dense_err, triu_err, and input cosine with 8-wide f64 accumulators ([#1009](https://github.com/kindlingai/tessera/issues/1009)) ([12a33b9](https://github.com/kindlingai/tessera/commit/12a33b99bcc6f17fcc3634101fc64bb2a69fe81a))
* **host:** add ARM64 NEON packed panel GEMM microkernel ([#937](https://github.com/kindlingai/tessera/issues/937)) ([066335d](https://github.com/kindlingai/tessera/commit/066335d790445e43d205c4680aa68c4a4651b418))
* **host:** pool thread vectors, borrow names, and hoist form dispatch in exec ([#993](https://github.com/kindlingai/tessera/issues/993)) ([71bddea](https://github.com/kindlingai/tessera/commit/71bddea439629d7c90accbe8f6e8fa0d50a1e9d5))
* **host:** reuse scratch buffers and accelerate narrow-float widening in lockstep dots ([#946](https://github.com/kindlingai/tessera/issues/946)) ([ee3f3d2](https://github.com/kindlingai/tessera/commit/ee3f3d26ae731d3e6f8604dc02d462a658e2146a))
* **host:** tile four keys per pass and reuse scratch buffers in attend_f32 ([#934](https://github.com/kindlingai/tessera/issues/934)) ([a2fd916](https://github.com/kindlingai/tessera/commit/a2fd916c1b7ec9b04ff98c554ae935aff0267469))
* **jit:** add independent per-thread SSA lowering and inline narrow/vector I/O ([#945](https://github.com/kindlingai/tessera/issues/945)) ([4ea7049](https://github.com/kindlingai/tessera/commit/4ea704926fd574517074941c3e9ba8ab55ae0680))
* **kernels,device,glm53-moe:** widen wide norm, tile MLA to 32 keys, and pipeline MoE cp.async ([#786](https://github.com/kindlingai/tessera/issues/786)) ([fb022a4](https://github.com/kindlingai/tessera/commit/fb022a4b58071d98c038fecff006415f98d06155))
* **kernels,metal-kernels,lower:** add Metal attn_res fusion, mix_join/mix_expand, vec16 l2_clip, strided norm, and shift scatter ([#998](https://github.com/kindlingai/tessera/issues/998)) ([0c268bb](https://github.com/kindlingai/tessera/commit/0c268bbaf999736ed1435f74b042b2f80cd2d916))
* **kernels:** add native Metal coalesced argmax and small-k top-k kernels ([#914](https://github.com/kindlingai/tessera/issues/914)) ([1ba755a](https://github.com/kindlingai/tessera/commit/1ba755ae6a59acc825b2d224053efa54e93309c1))
* **kernels:** add native Metal decode and simdgroup_matrix prefill for batched matmuls ([#900](https://github.com/kindlingai/tessera/issues/900)) ([34a1048](https://github.com/kindlingai/tessera/commit/34a1048de9d44162dcacbdc19d6f5b9443068001))
* **kernels:** add native Metal simdgroup_matrix 3x3 neighbours convolution kernel ([#924](https://github.com/kindlingai/tessera/issues/924)) ([6131a3a](https://github.com/kindlingai/tessera/commit/6131a3a0a742131d29446e1e1819bb21fd7b89a0))
* **kernels:** add single-launch in-place Metal RoPE kernel ([#915](https://github.com/kindlingai/tessera/issues/915)) ([49f9521](https://github.com/kindlingai/tessera/commit/49f9521c5b643a87779e7f2c1fd6f3ffa2716cdf))
* **kernels:** add warp- and block-parallel softmax rule with register caching and narrow forms ([#941](https://github.com/kindlingai/tessera/issues/941)) ([3a3e48d](https://github.com/kindlingai/tessera/commit/3a3e48d7940e7d7019dd95772e429ef20b01e1f8))
* **kernels:** support narrow float forms directly in hadamard ([#919](https://github.com/kindlingai/tessera/issues/919)) ([a649e07](https://github.com/kindlingai/tessera/commit/a649e07b5bbc4b30bc65078bf81febbb33e5292f))
* **kernels:** support narrow float forms directly in take ([#982](https://github.com/kindlingai/tessera/issues/982)) ([09b632a](https://github.com/kindlingai/tessera/commit/09b632a9e253fe209d28461811a0760040c46eeb))
* **kernels:** vectorize allow mask, skip masked reads, and support narrow floats ([#927](https://github.com/kindlingai/tessera/issues/927)) ([4ab1b04](https://github.com/kindlingai/tessera/commit/4ab1b048958063b39438e11fb3897a67a0a0c504))
* **kernels:** vectorize cast and support narrow float outputs directly in cast_f32 ([#947](https://github.com/kindlingai/tessera/issues/947)) ([27358da](https://github.com/kindlingai/tessera/commit/27358da124954e013fbf8b81395a8d85e5d81e68))
* **kernels:** vectorize gather and kept_gather with load4/store4 ([#916](https://github.com/kindlingai/tessera/issues/916)) ([aad26d8](https://github.com/kindlingai/tessera/commit/aad26d853f391e06fd28d72ec0ba778b583ec768))
* **kernels:** vectorize kept_join with load4/store4 and branch-local kept lookups ([#943](https://github.com/kindlingai/tessera/issues/943)) ([3878a26](https://github.com/kindlingai/tessera/commit/3878a26f38cd7f5237eed9092f252ee5911a9f70))
* **kernels:** vectorize mask and causal, skip masked reads, and support narrow floats ([#1028](https://github.com/kindlingai/tessera/issues/1028)) ([4b43e42](https://github.com/kindlingai/tessera/commit/4b43e42e359ef00cfc2ece9a61c63cb712bb0a10))
* **kernels:** vectorize mean/mix and support narrow float forms directly ([#917](https://github.com/kindlingai/tessera/issues/917)) ([88c3ef2](https://github.com/kindlingai/tessera/commit/88c3ef288002d516e786d6126e26ad698f0206fe))
* **kv,run:** start KV tier demotes beside the step ([#870](https://github.com/kindlingai/tessera/issues/870)) ([14bc7fe](https://github.com/kindlingai/tessera/commit/14bc7fe9e51392ca66ff5ec759c470cb70e7d5a4))
* **kv:** optimize prefix trie with inline small edges, max_idx pruning, whole-edge memcmp, and lazy eviction ([#953](https://github.com/kindlingai/tessera/issues/953)) ([2fc9a8e](https://github.com/kindlingai/tessera/commit/2fc9a8e7ec1bc274189eec5285ae99995ab6cff7))
* **kv:** query available host memory on macOS to enable SpareCache ([#949](https://github.com/kindlingai/tessera/issues/949)) ([75c9b75](https://github.com/kindlingai/tessera/commit/75c9b758f554a7dc00e17877b292619599c631fe))
* **kv:** read pages directly into dst, interleave SipHash page_keys, and compact LruClock ([#950](https://github.com/kindlingai/tessera/issues/950)) ([6ad39b5](https://github.com/kindlingai/tessera/commit/6ad39b59bc734fa348dd67613de3d467d6864ed1))
* **linear:** add CUDA stacked_fused BF16 matmul with view peeling ([#905](https://github.com/kindlingai/tessera/issues/905)) ([98c3ca9](https://github.com/kindlingai/tessera/commit/98c3ca941ee747a9496579aa2f956c4b3abd9dfe))
* **linear:** add Metal GEMV, bf16 MMA prefill, and fused trellis MoE kernels ([#886](https://github.com/kindlingai/tessera/issues/886)) ([770a41b](https://github.com/kindlingai/tessera/commit/770a41bdb7822bd88591ccf5b2c44da962bf6730))
* **linear:** add native Metal block-quantized decode kernel ([#864](https://github.com/kindlingai/tessera/issues/864)) ([18f1505](https://github.com/kindlingai/tessera/commit/18f150513fe02c3866a957e19bd882cced2bd08c))
* **linear:** add native Metal coalesced kernel for picked MoE matmuls ([#883](https://github.com/kindlingai/tessera/issues/883)) ([8581edd](https://github.com/kindlingai/tessera/commit/8581edd0228905557bd5c19eb75e11248f64571b))
* **linear:** add native Metal decode and simdgroup_matrix prefill kernels for stacked matmuls ([#911](https://github.com/kindlingai/tessera/issues/911)) ([21104ab](https://github.com/kindlingai/tessera/commit/21104aba55cf50c9847e3c7caa2558b71d6839af))
* **linear:** add native Metal simdgroup_matrix prefill matmul for narrow and block-quantized weights ([#877](https://github.com/kindlingai/tessera/issues/877)) ([af08dd1](https://github.com/kindlingai/tessera/commit/af08dd140e50e2205ed8d888a354c7cc27c32acb))
* **load:** eliminate per-line and per-chunk allocations in SSE stream parsing and use O(N) percentile selection ([#1016](https://github.com/kindlingai/tessera/issues/1016)) ([20861e6](https://github.com/kindlingai/tessera/commit/20861e67f7291010edff6e1424422dacf47003bb))
* **lower,kernels,models:** vectorize join, add SIMD lane_l2_clip, and CSE Inkling-2 block states ([#888](https://github.com/kindlingai/tessera/issues/888)) ([a9ce6f2](https://github.com/kindlingai/tessera/commit/a9ce6f2454a6b468d24d26a7ffe1ba9a67b983b3))
* **lower:** eliminate per-op source hashing and cache unmeasured cost estimates ([#831](https://github.com/kindlingai/tessera/issues/831)) ([7e8544d](https://github.com/kindlingai/tessera/commit/7e8544dc8dd3456e6aefdd52fc75766172c97ae9))
* **lower:** replace O(N^2) linear scans with dense O(1) index map in cut/cut_region ([#966](https://github.com/kindlingai/tessera/issues/966)) ([ab81b0a](https://github.com/kindlingai/tessera/commit/ab81b0a258238e177eb51a8aea66f20db6f83ae0))
* **lower:** vectorize kept-row scatter with load4/store4 ([#948](https://github.com/kindlingai/tessera/issues/948)) ([ff95f64](https://github.com/kindlingai/tessera/commit/ff95f6423ab3d64110950c9931c2868a9bdea5f0))
* **mem:** eliminate allocations in Layout::is_contiguous, division in offsets, and per-element copies in View::packed ([#975](https://github.com/kindlingai/tessera/issues/975)) ([b007155](https://github.com/kindlingai/tessera/commit/b007155198b5014392a896679a6d50025387176a))
* **mem:** move Vec storage zero-copy in Tensor constructors, skip pre-zeroing in from_bytes, and vectorize cast ([#1022](https://github.com/kindlingai/tessera/issues/1022)) ([a63f699](https://github.com/kindlingai/tessera/commit/a63f6990f4106de79d673ffcaf43d4edb7ccfd69))
* **mem:** specialize full-block pack and dot loops by bit width and layout ([#940](https://github.com/kindlingai/tessera/issues/940)) ([f97fe4d](https://github.com/kindlingai/tessera/commit/f97fe4d9d9ac4c8d8002f89d7bb0e173d9b48ab9))
* **metal-attention,attention:** upgrade flash_sunk_metal to 8sg 2x4 Toeplitz MMA, fuse sconv residual, and add kv_norm_scatter ([#997](https://github.com/kindlingai/tessera/issues/997)) ([e9f93da](https://github.com/kindlingai/tessera/commit/e9f93da0b8548e962787fb932251f61a6bf9f5e4))
* **metal-linear:** add adaptive tile sizes and 128-thread layout to tiled_metal ([#1002](https://github.com/kindlingai/tessera/issues/1002)) ([4277062](https://github.com/kindlingai/tessera/commit/4277062997a802ac41224a8b648e8aaa5010ac7a))
* **metal-linear:** add ThinMetal tall-skinny matmul for small N ([#1034](https://github.com/kindlingai/tessera/issues/1034)) ([11396b8](https://github.com/kindlingai/tessera/commit/11396b8c7aac1e893c354663479fa61ffdd73e6d))
* **metal-linear:** fuse tanh, sigmoid, and gated multiply post-ops into tiled_metal ([#1027](https://github.com/kindlingai/tessera/issues/1027)) ([e3132eb](https://github.com/kindlingai/tessera/commit/e3132eb96f916a69c73be764d682cbfd77366e0c))
* **metal-linear:** optimize block_metal unpack, M=5..8 FP32 MMA, and small-N occupancy ([#984](https://github.com/kindlingai/tessera/issues/984)) ([83292f0](https://github.com/kindlingai/tessera/commit/83292f0bd71bb680673e568db4c0d29ae2f4af3f))
* **metal,lower,run:** enable concurrent Metal compute waves and wave-aware scratch reuse ([#885](https://github.com/kindlingai/tessera/issues/885)) ([6b9bdf1](https://github.com/kindlingai/tessera/commit/6b9bdf18c5af42793ec69d275879ddc69925bf95))
* **recipe:** reuse HTTP agent and stream JSON headers and manifests in hub ([#1023](https://github.com/kindlingai/tessera/issues/1023)) ([bf8906a](https://github.com/kindlingai/tessera/commit/bf8906aba696659df6145af602b393c72df7df17))
* **rules:** complete mm_load/knobs, O(1) Spool, add build hygiene scripts ([#811](https://github.com/kindlingai/tessera/issues/811)) ([7ff1e38](https://github.com/kindlingai/tessera/commit/7ff1e38d4de11acd20e6b9966fa3b250d14b1102))
* **run:** copy promoted experts beside the next step ([#865](https://github.com/kindlingai/tessera/issues/865)) ([e378c37](https://github.com/kindlingai/tessera/commit/e378c37af9435e3f13ecdeb43637b2f797fd2f36))
* **run:** lend idle scratch to the expert cache ([#932](https://github.com/kindlingai/tessera/issues/932)) ([196e288](https://github.com/kindlingai/tessera/commit/196e288e1d5cff25e5b85028f996a75b97c66f45))
* **run:** make staged copies take turns with cross-rank sums ([#920](https://github.com/kindlingai/tessera/issues/920)) ([9a5a30e](https://github.com/kindlingai/tessera/commit/9a5a30e6616a191eeb98f226af7c9cfb64eaedc4))
* **run:** take turns only when sums share the host bus ([#923](https://github.com/kindlingai/tessera/issues/923)) ([996479d](https://github.com/kindlingai/tessera/commit/996479d6337819c79fcc668da9a86ac0eab5a55b))
* **run:** use full unified working set on integrated GPUs ([#904](https://github.com/kindlingai/tessera/issues/904)) ([4723ed9](https://github.com/kindlingai/tessera/commit/4723ed9420c4687fd9b39100dc7b0e5e7c64273f))
* **serve:** accelerate Base64 encoding with ARM64 NEON vld3/vtbl4/vst4 and branchless byte chunks ([#1010](https://github.com/kindlingai/tessera/issues/1010)) ([616c3e8](https://github.com/kindlingai/tessera/commit/616c3e8464496d16cc8cb4641ca80d343162f87a))
* **serve:** size host-tier KV VRAM from actual graph row widths ([#1033](https://github.com/kindlingai/tessera/issues/1033)) ([4190874](https://github.com/kindlingai/tessera/commit/41908749c08fc9d33bb81093ff285b34031d6216))
* **sim:** add Apple M4 chip cost model and Metal generic scaling ([#848](https://github.com/kindlingai/tessera/issues/848)) ([08c6416](https://github.com/kindlingai/tessera/commit/08c6416741532f0e859bf683b5db4f651096bf2b))
* **tasks:** accelerate PNG encoding with single-buffer streaming, slicing-by-8/ARMv8 CRC-32, and deferred-modulo Adler-32 ([#999](https://github.com/kindlingai/tessera/issues/999)) ([9314a1a](https://github.com/kindlingai/tessera/commit/9314a1a524bce3fdb0df728c634281fbafcf6ca6))
* **tasks:** precompute VAE neighbour indices, split branchless interior loop, and pre-size RGBA conversion ([#1001](https://github.com/kindlingai/tessera/issues/1001)) ([a0c827a](https://github.com/kindlingai/tessera/commit/a0c827adaea333822da06f449cbc3705b0f9e0d0))
* **tasks:** replace Vec::drain with power-of-two ring in ToolGuide and eliminate clones in scopes ([#1017](https://github.com/kindlingai/tessera/issues/1017)) ([d0b77f1](https://github.com/kindlingai/tessera/commit/d0b77f18d03536e586acbdb1b96c550992e45a2b))
* **testkit:** vectorize cosine_f32 with 8-wide accumulators and block-filter argmax ([#1003](https://github.com/kindlingai/tessera/issues/1003)) ([555311b](https://github.com/kindlingai/tessera/commit/555311b70aea7538a3ab7486c4a2f730d60e33b5))

## [0.4.5](https://github.com/kindlingai/tessera/compare/v0.4.4...v0.4.5) (2026-11-27)


### Features

* **attend:** add optional per-head attention sinks ([#722](https://github.com/kindlingai/tessera/issues/722)) ([499017e](https://github.com/kindlingai/tessera/commit/499017ecf8bb63fea3331b97897bc85a0030139d))
* **calibrate:** add ragged MLA/GQA and Zipf MoE harnesses ([#778](https://github.com/kindlingai/tessera/issues/778)) ([5726f1d](https://github.com/kindlingai/tessera/commit/5726f1d65b2dbd3129773d753ba5c670e9859d0a))
* **calibrate:** sweep any subject's plan across one dimension ([#672](https://github.com/kindlingai/tessera/issues/672)) ([18bb06f](https://github.com/kindlingai/tessera/commit/18bb06faabfaaeb0b2f43c954e46b038b97f15b4))
* **cli:** add tesserax size ([#643](https://github.com/kindlingai/tessera/issues/643)) ([c3b10c7](https://github.com/kindlingai/tessera/commit/c3b10c7d60b24c846549cbf4728813ffd4b6b3ff))
* **cli:** allow --model to override a recipe's weights path ([#703](https://github.com/kindlingai/tessera/issues/703)) ([1ad8ed3](https://github.com/kindlingai/tessera/commit/1ad8ed35d30587e6aeed321ef170fd3b71af586a))
* **comm:** add dual-root arx RoCE ring all-reduce ([#660](https://github.com/kindlingai/tessera/issues/660)) ([33c17be](https://github.com/kindlingai/tessera/commit/33c17be04da1ac6774fb0dfdf062767edfbbb69e))
* **device:** let fast_mm and fast attention take any row count ([#680](https://github.com/kindlingai/tessera/issues/680)) ([e33fffd](https://github.com/kindlingai/tessera/commit/e33fffd5a9013d07aa6c1bc605676aaa3957c4b5))
* **engine,serve:** add continuous-batching DFlash speculative decoding ([#656](https://github.com/kindlingai/tessera/issues/656)) ([2fa3db0](https://github.com/kindlingai/tessera/commit/2fa3db04d77053796071f987c3234e4b04d1cff6))
* **engine,serve:** wire chunked prefill into speculative decoders ([#618](https://github.com/kindlingai/tessera/issues/618)) ([4fab0cf](https://github.com/kindlingai/tessera/commit/4fab0cf61f80736a07310c05a77022588b8bd0ab))
* **engine:** apply guide logit edits on the device head ([#630](https://github.com/kindlingai/tessera/issues/630)) ([9a90ac3](https://github.com/kindlingai/tessera/commit/9a90ac3539cdfbeb03573702c762a338d339d46e))
* **engine:** apply guides under solo speculative decoding ([#648](https://github.com/kindlingai/tessera/issues/648)) ([e530b97](https://github.com/kindlingai/tessera/commit/e530b97c03573fdd79a6db3cdf77dbc3026e15a9))
* **engine:** clamp default prefill chunks to FAST_MAX_ROWS and time P2P sums ([#655](https://github.com/kindlingai/tessera/issues/655)) ([2704f63](https://github.com/kindlingai/tessera/commit/2704f6332ef26f8e428ee7357df9e7d79b2e261b))
* **engine:** let guides edit logits, stack guides and apply penalties ([#621](https://github.com/kindlingai/tessera/issues/621)) ([8b285d6](https://github.com/kindlingai/tessera/commit/8b285d6af19d48248829bc95a07634a0fd78e4d4))
* **engine:** roll drafter KV window when BatchDFlash target context exceeds drafter ([#715](https://github.com/kindlingai/tessera/issues/715)) ([ea70dd5](https://github.com/kindlingai/tessera/commit/ea70dd5fa139db2ce9ef7fcd31cabcecdda48ca8))
* **engine:** support prefix reuse in BatchDFlash ([#688](https://github.com/kindlingai/tessera/issues/688)) ([0f4a6e6](https://github.com/kindlingai/tessera/commit/0f4a6e6d0c333cc9767ca0bb98fb2fd8cac5dacf))
* **engine:** support prefix reuse in BatchMtp ([#687](https://github.com/kindlingai/tessera/issues/687)) ([0b7f455](https://github.com/kindlingai/tessera/commit/0b7f455bb3cd992ee8e8c2417efce78ddd58d116))
* **engine:** support sampling parameters under speculative decoding ([#689](https://github.com/kindlingai/tessera/issues/689)) ([3e15b6d](https://github.com/kindlingai/tessera/commit/3e15b6d3fc7ea0f7c8ebd286ba085987ca03fcc4))
* **engine:** verify recurrent state from one checkpoint under speculation ([#636](https://github.com/kindlingai/tessera/issues/636)) ([3b41e5c](https://github.com/kindlingai/tessera/commit/3b41e5cea7c5e70a0718e5776c43533bdbf76b12))
* **gpukit,run:** report kernel register, memory, spill, and occupancy attrs ([#768](https://github.com/kindlingai/tessera/issues/768)) ([db95514](https://github.com/kindlingai/tessera/commit/db95514b6b147f5889fdaa122a3f825ae9538f28))
* **gpukit:** borrow GB10 display carveout from spark-attic for KV cache ([#714](https://github.com/kindlingai/tessera/issues/714)) ([4bb3510](https://github.com/kindlingai/tessera/commit/4bb35109ae36508debf546ed41b0e4693be57ebb))
* **graph,lower,engine:** add split_batch two-microbatch comm/compute overlap ([#733](https://github.com/kindlingai/tessera/issues/733)) ([5d9f87a](https://github.com/kindlingai/tessera/commit/5d9f87acf436221dc4d8e713db110ecdc15e9730))
* **graph:** add row ownership to the graph and the CPU oracle ([#668](https://github.com/kindlingai/tessera/issues/668)) ([ee60219](https://github.com/kindlingai/tessera/commit/ee6021919760cf98903c884e755db925a6eca6cf))
* **hy4:** add exlr8 latent-MoE/Engram loading and HY4-flash recipes ([#783](https://github.com/kindlingai/tessera/issues/783)) ([f44d221](https://github.com/kindlingai/tessera/commit/f44d221f0ed783ddc88371ed6e5146c2b6e65b4b))
* **kv,engine,serve:** add gr8-style --kv-store grammar and default host-RAM tier ([#758](https://github.com/kindlingai/tessera/issues/758)) ([ddd90be](https://github.com/kindlingai/tessera/commit/ddd90be7bb80ac585bb265562d514ea4a2e5192c))
* **kv,lower,run,device,engine,serve:** add TIER_HOST pinned host tier for sparse MLA KV ([#769](https://github.com/kindlingai/tessera/issues/769)) ([6abcd44](https://github.com/kindlingai/tessera/commit/6abcd4402baf0a00cd6f7a22e9f0ed63a748a8b6))
* **kv:** add content-addressed SSD KV page cache ([#692](https://github.com/kindlingai/tessera/issues/692)) ([3cc69dd](https://github.com/kindlingai/tessera/commit/3cc69ddb7fd3e073406630cc2192eb57acead6b7))
* **lower,run,device,engine:** add row ownership lowering, GPU collectives, and auto-activation ([#784](https://github.com/kindlingai/tessera/issues/784)) ([be2dad2](https://github.com/kindlingai/tessera/commit/be2dad2b87ac7c35e1f736dacbf169a1f86c5f4b))
* **lower:** add dtype rules by spot for recipes and --dtype ([#634](https://github.com/kindlingai/tessera/issues/634)) ([0b9ddef](https://github.com/kindlingai/tessera/commit/0b9ddef79eefd67a04b373d0ff67f44dc8782789))
* **lower:** add kernel shape rules for recipes and --shape ([#638](https://github.com/kindlingai/tessera/issues/638)) ([04a13e4](https://github.com/kindlingai/tessera/commit/04a13e45b155fbe3c5593aebf8550c03907d1d5a))
* **models,bundle:** add Hy4-flash (hy_v4_flash) model graph and loader ([#724](https://github.com/kindlingai/tessera/issues/724)) ([f3d58f0](https://github.com/kindlingai/tessera/commit/f3d58f091fbaa96dd076c7e8889c76c659fbf070))
* **models:** add qwen2 decoder graph with Q, K, and V projection biases ([#725](https://github.com/kindlingai/tessera/issues/725)) ([d6b711e](https://github.com/kindlingai/tessera/commit/d6b711e58bbe22ce87b6eece75e66df9e9306b8e))
* **models:** add qwen3_moe decoder graph with separate routed experts ([#730](https://github.com/kindlingai/tessera/issues/730)) ([573b726](https://github.com/kindlingai/tessera/commit/573b7265ce5d2b237dae166da641405d1bf1d987))
* **models:** add qwen35 stepper graph for serving hybrid DeltaNet models ([#726](https://github.com/kindlingai/tessera/issues/726)) ([519a2e6](https://github.com/kindlingai/tessera/commit/519a2e6b97fd318934770b2f37a0b5b3856ae04b))
* **models:** support Gemma 4 E2B double-wide MLP, unified 12B, and 31B tied-KV variants ([#700](https://github.com/kindlingai/tessera/issues/700)) ([8d620ff](https://github.com/kindlingai/tessera/commit/8d620ff44a6fffbb776f28cdd0e39152ad32e1b1))
* **p2p:** add block-scaled FP8 wire transport for P2P all-reduce ([#650](https://github.com/kindlingai/tessera/issues/650)) ([7ebbd04](https://github.com/kindlingai/tessera/commit/7ebbd043455769ec861ce76e86aa62dcc60b2f7f))
* **plan,gpukit:** add multi-lane streams and automatic cross-lane event sync ([#721](https://github.com/kindlingai/tessera/issues/721)) ([d8887d1](https://github.com/kindlingai/tessera/commit/d8887d196bdb684020b3b830a63afb44a54430c5))
* **recipes:** add GLM-5.3 exlr8 recipe form for four GB10 ranks ([#706](https://github.com/kindlingai/tessera/issues/706)) ([a75495d](https://github.com/kindlingai/tessera/commit/a75495d19a8159b00572c0a2fc3e997594ccdddd))
* report structured progress from downloads and model loads ([#619](https://github.com/kindlingai/tessera/issues/619)) ([8d8708e](https://github.com/kindlingai/tessera/commit/8d8708eba7d15f8dff24c514ba1c40681009dd58))
* **run,device:** profile inside CUDA graphs and flag-gate collective timing ([#755](https://github.com/kindlingai/tessera/issues/755)) ([7e540a4](https://github.com/kindlingai/tessera/commit/7e540a4483774c4bb8f9715867fa63b10ef84a28))
* **run:** profile rows by kernel sizes, with work and byte rates ([#666](https://github.com/kindlingai/tessera/issues/666)) ([b68e2da](https://github.com/kindlingai/tessera/commit/b68e2daeffefa373c6068e310e1a7b00bb0b36e0))
* **serve:** accept --port 0 and write the bound port to --port-file ([#756](https://github.com/kindlingai/tessera/issues/756)) ([51d83b8](https://github.com/kindlingai/tessera/commit/51d83b8badc99ea771d7f4d9bfc9a1c25985eb5b))
* **serve:** accept formats and penalties under solo speculative decoding ([#652](https://github.com/kindlingai/tessera/issues/652)) ([0e5b5df](https://github.com/kindlingai/tessera/commit/0e5b5dfdfc52e4885499875229ed6de72bb3d34f))
* **serve:** accept neutral OpenAI SDK request fields ([#748](https://github.com/kindlingai/tessera/issues/748)) ([c4e5c6c](https://github.com/kindlingai/tessera/commit/c4e5c6c66fffc257f08fc5fbfa3411865480c1dc))
* **serve:** accept top-level reasoning_effort on chat requests ([#681](https://github.com/kindlingai/tessera/issues/681)) ([3422c92](https://github.com/kindlingai/tessera/commit/3422c92e718ba606dcb629cdbb5275bf32bfdfa7))
* **serve:** add --layers to keep only the first n layers ([#628](https://github.com/kindlingai/tessera/issues/628)) ([3753d52](https://github.com/kindlingai/tessera/commit/3753d52c10d107c9a56ecd381ada10c97aecdce2))
* **serve:** add a sequence penalty against verbatim loops ([#657](https://github.com/kindlingai/tessera/issues/657)) ([d052993](https://github.com/kindlingai/tessera/commit/d052993d48f1d4e90447a5f5167e6ec24c2beb73))
* **serve:** add Anthropic /v1/messages endpoint ([#684](https://github.com/kindlingai/tessera/issues/684)) ([f99f695](https://github.com/kindlingai/tessera/commit/f99f6950054e3bbc11f167167f304662509e0570))
* **serve:** add GET /v1/models/{id} model retrieval route ([#683](https://github.com/kindlingai/tessera/issues/683)) ([e149b8a](https://github.com/kindlingai/tessera/commit/e149b8a90c6b721caf0bbb1b48bdc49e5c170fa2))
* **serve:** add optional --api-key authentication for API routes ([#699](https://github.com/kindlingai/tessera/issues/699)) ([1afcba7](https://github.com/kindlingai/tessera/commit/1afcba7df76f3d90dca665fe6013588e2ae746f8))
* **serve:** add optional --cors-origin headers and OPTIONS preflight ([#711](https://github.com/kindlingai/tessera/issues/711)) ([566f97f](https://github.com/kindlingai/tessera/commit/566f97fa71213a989d68a67f48c74972f34ec00d))
* **serve:** let scope moves match short token sequences ([#654](https://github.com/kindlingai/tessera/issues/654)) ([4cda636](https://github.com/kindlingai/tessera/commit/4cda6368e0239942d55ce260d8871e87d73a58cd))
* **serve:** profile single requests with TESSERA_PROFILE=dynamic ([#627](https://github.com/kindlingai/tessera/issues/627)) ([1d21e9d](https://github.com/kindlingai/tessera/commit/1d21e9df4d1ff4989bb374e3df89e6a91f093a81))
* **serve:** refuse to boot when lowering falls off the fast path ([#728](https://github.com/kindlingai/tessera/issues/728)) ([0cc126e](https://github.com/kindlingai/tessera/commit/0cc126e8be11b39c5f3e969c63a87fe69c28e3e4))
* **serve:** refuse to boot when weights must stream ([#729](https://github.com/kindlingai/tessera/issues/729)) ([7254c84](https://github.com/kindlingai/tessera/commit/7254c84c140dc47cb5752e339017ad0d791cb29b))
* **serve:** report load steps for klein and embed models ([#620](https://github.com/kindlingai/tessera/issues/620)) ([71b94cc](https://github.com/kindlingai/tessera/commit/71b94cc908373e659ca0fc8dd2815340ed1f99fb))
* **serve:** report reasoning_tokens in completion_tokens_details ([#705](https://github.com/kindlingai/tessera/issues/705)) ([200e9fb](https://github.com/kindlingai/tessera/commit/200e9fb05a9ea782487b5634a6395ff9ed7901a9))
* **serve:** scope logit penalties to answer, thinking and tool calls ([#647](https://github.com/kindlingai/tessera/issues/647)) ([9c8b96e](https://github.com/kindlingai/tessera/commit/9c8b96e35506095cabde8318cff146ad031c78a8))
* **serve:** serve several models that take turns on one device ([#642](https://github.com/kindlingai/tessera/issues/642)) ([641b9d7](https://github.com/kindlingai/tessera/commit/641b9d70a319de623dcb9ebc0cd7ef8088de96a1))
* **serve:** support chunked transfer-encoding on HTTP request bodies ([#685](https://github.com/kindlingai/tessera/issues/685)) ([e86ab9a](https://github.com/kindlingai/tessera/commit/e86ab9a60094f56fad609efa3856142c7de3a7b5))
* **serve:** support min_tokens on chat and completion requests ([#682](https://github.com/kindlingai/tessera/issues/682)) ([cdce1ff](https://github.com/kindlingai/tessera/commit/cdce1ff75955f047fb8690fdc19f6388c876c8b3))
* **serve:** support parallel_tool_calls=false on chat completions ([#743](https://github.com/kindlingai/tessera/issues/743)) ([1f69661](https://github.com/kindlingai/tessera/commit/1f6966172031953449c5a99c2d86813b9f1147e9))
* **serve:** support required and named tool_choice on chat completions ([#686](https://github.com/kindlingai/tessera/issues/686)) ([3fe4a2a](https://github.com/kindlingai/tessera/commit/3fe4a2a20d7ab2498cf6ce0ffd3ce35eb73b5f49))
* **serve:** warn at boot when a prefill step leaves the fast path ([#673](https://github.com/kindlingai/tessera/issues/673)) ([a91162b](https://github.com/kindlingai/tessera/commit/a91162b390226c73518435351a5b7b08ada7a8e5))
* **tiers:** add a board that sets PR tiers as a GitHub App ([#738](https://github.com/kindlingai/tessera/issues/738)) ([a6c5687](https://github.com/kindlingai/tessera/commit/a6c5687d1a7baf524500ef472d1ec1674a4001d7))


### Bug Fixes

* **bundle:** bound sliding-window DFlash drafter KV context ([#691](https://github.com/kindlingai/tessera/issues/691)) ([0193c9a](https://github.com/kindlingai/tessera/commit/0193c9afc3f056019dac40885e090fc0a6253fd7))
* **bundle:** forward manifest in load_module ([#694](https://github.com/kindlingai/tessera/issues/694)) ([cdccbac](https://github.com/kindlingai/tessera/commit/cdccbac156bbc2f95034f189adb5796a6b14f366))
* **bundle:** map developer role to system when template lacks developer ([#693](https://github.com/kindlingai/tessera/issues/693)) ([132d980](https://github.com/kindlingai/tessera/commit/132d980249954e70632a795342a91b4f9ea13357))
* **checkpoint:** say what to do when a manifest mixes widths ([#659](https://github.com/kindlingai/tessera/issues/659)) ([29e321d](https://github.com/kindlingai/tessera/commit/29e321d520dfacce3e29cad48e2cdd9117c31b04))
* **ci:** run the build jobs on pushes and pull requests again ([#772](https://github.com/kindlingai/tessera/issues/772)) ([cdeb01c](https://github.com/kindlingai/tessera/commit/cdeb01c79ad0ad215241430e026e332fb6ff6463))
* **comm:** report a peer's reset stream as a link error ([#757](https://github.com/kindlingai/tessera/issues/757)) ([d891228](https://github.com/kindlingai/tessera/commit/d8912288d411d98263204c5378fba0cbe32889b5))
* **device:** honor the mxfp8 splits knob at prefill and explain attention declines ([#667](https://github.com/kindlingai/tessera/issues/667)) ([a031663](https://github.com/kindlingai/tessera/commit/a0316638f4720ffd3c843168b8261369216ecc3b))
* **engine:** cap sliding-window drafter taps to window size ([#690](https://github.com/kindlingai/tessera/issues/690)) ([f265230](https://github.com/kindlingai/tessera/commit/f26523075dbb6703e82e8e61c1d728a604bbdb59))
* **engine:** map slot zero in solo speculative loops under shared paged KV ([#745](https://github.com/kindlingai/tessera/issues/745)) ([241f6bb](https://github.com/kindlingai/tessera/commit/241f6bbc74f7e04250c8cdd73dbc4f0d128833c6))
* **engine:** wire paged KV lanes in BatchMtp and MtpDrafter ([#744](https://github.com/kindlingai/tessera/issues/744)) ([345d42a](https://github.com/kindlingai/tessera/commit/345d42a14859418e677124cf74e1f04b49e20968))
* **glm53-moe:** use z_chunks=0 sentinel for prefill finish ([#782](https://github.com/kindlingai/tessera/issues/782)) ([5016e68](https://github.com/kindlingai/tessera/commit/5016e68a33b06ef98647bdcdaeb734ba76193068))
* **host:** read integer buffers with every bit in the lockstep executor ([#649](https://github.com/kindlingai/tessera/issues/649)) ([bc19bb1](https://github.com/kindlingai/tessera/commit/bc19bb1eec21456559bf0050b1c981975bc37b3b))
* **lower:** decline kernels whose launch grid exceeds device limits ([#676](https://github.com/kindlingai/tessera/issues/676)) ([dde3df7](https://github.com/kindlingai/tessera/commit/dde3df7c070d3e1d85d700293d2faacc0ffe35d2))
* **lower:** keep a swallowed cover as fallback when favoring a rule ([#716](https://github.com/kindlingai/tessera/issues/716)) ([859f11d](https://github.com/kindlingai/tessera/commit/859f11d666be04e1f6840a037f1eebaf0b142758))
* **metal:** drain autorelease pool around Metal command buffers ([#702](https://github.com/kindlingai/tessera/issues/702)) ([4dc397f](https://github.com/kindlingai/tessera/commit/4dc397fd27d7f97ceb2c1130efa3006c4e79659c))
* **models:** apply interleaved RoPE to MLA indexer queries and keys ([#742](https://github.com/kindlingai/tessera/issues/742)) ([65a67ea](https://github.com/kindlingai/tessera/commit/65a67eaaaa8cd9f83fe62925ec6a344cd5fe3256))
* **models:** apply RoPE to MLA Lightning Indexer queries and keys ([#737](https://github.com/kindlingai/tessera/issues/737)) ([ff4350b](https://github.com/kindlingai/tessera/commit/ff4350beead0f6e809f93ca4fce1e19b08cefb65))
* **p2p:** cap block threads at 512 with launch bounds to prevent register overflow ([#633](https://github.com/kindlingai/tessera/issues/633)) ([5fbedf1](https://github.com/kindlingai/tessera/commit/5fbedf160253eaea8f84765f28c03d53718d9992))
* **plan,device:** keep unoverlapped collectives on lane 0 and cap gather grids ([#741](https://github.com/kindlingai/tessera/issues/741)) ([3d1c6cd](https://github.com/kindlingai/tessera/commit/3d1c6cd7e4a538b5e9b1ec899e28926887ad5e25))
* **recipe:** allow PyTorch weight files in HF lookup ([#734](https://github.com/kindlingai/tessera/issues/734)) ([5b19783](https://github.com/kindlingai/tessera/commit/5b19783f0cad001a4d4203172c05e1305cc722f4))
* **recipe:** build modules from the recipe directory ([#658](https://github.com/kindlingai/tessera/issues/658)) ([cf83c1f](https://github.com/kindlingai/tessera/commit/cf83c1f8c65e8fc283900e28d9bf1c5518698c74))
* **run,lower:** reuse loaded weight arenas on subset plans and free unread temp scratch ([#679](https://github.com/kindlingai/tessera/issues/679)) ([c5c8df6](https://github.com/kindlingai/tessera/commit/c5c8df6f7e9f4cd6775fbb0a0181bfb4a4342fdb))
* **serve:** refuse sampling under speculative decoding ([#624](https://github.com/kindlingai/tessera/issues/624)) ([4361586](https://github.com/kindlingai/tessera/commit/43615864d057201ea3a0899aeedef9e3a3bf3f9b))
* **serve:** set min_tokens in the /v1/messages answer params ([ea972a1](https://github.com/kindlingai/tessera/commit/ea972a117af111a983f8ad738959d20fbc8cdfa3))
* **serve:** size ranked layouts offline without opening peer sockets ([#750](https://github.com/kindlingai/tessera/issues/750)) ([ba8924e](https://github.com/kindlingai/tessera/commit/ba8924e8231ec0fd52282a694fa8d452c24e3ef2))
* **serve:** wait for follower ranks to finish loading before serving ([#739](https://github.com/kindlingai/tessera/issues/739)) ([f133d60](https://github.com/kindlingai/tessera/commit/f133d60d1456c7fd9764c386c29632b15e8b06c2))


### Performance

* **arx:** add coalesced FP8 wire format, 48-block grid, and stub support ([#713](https://github.com/kindlingai/tessera/issues/713)) ([d6ee492](https://github.com/kindlingai/tessera/commit/d6ee492576f00e6267f7c6d73e7a6fd1b85c557c))
* **attend:** add 8-row query-tiled fast_indexer with register Q and shared K ([#664](https://github.com/kindlingai/tessera/issues/664)) ([fa4764e](https://github.com/kindlingai/tessera/commit/fa4764e9635f4aeb4064be1296c29ca2583f2c04))
* **attend:** fuse single-split MLA/GQA epilogue, reverse row order, and use native BF16 MMA ([#663](https://github.com/kindlingai/tessera/issues/663)) ([a1094fa](https://github.com/kindlingai/tessera/commit/a1094fae59d37fdf19ec96594fd4e110dbb5d166))
* **attend:** keep at least 4 K-splits for prefill MLA and GQA attention ([#637](https://github.com/kindlingai/tessera/issues/637)) ([56fa148](https://github.com/kindlingai/tessera/commit/56fa1484359ac5832be4636ab08ddd54136614dc))
* **attend:** support paged KV in fast_mla_attend, fast_gqa_attend, and fast_indexer ([#651](https://github.com/kindlingai/tessera/issues/651)) ([aa09da1](https://github.com/kindlingai/tessera/commit/aa09da1ebd49fc64658063cd179ff7f28002f5ea))
* **attend:** widen fast_mla_attend to 8 warps, 32-key tiles, ldmatrix, and FP8 prefetch ([#662](https://github.com/kindlingai/tessera/issues/662)) ([fb30263](https://github.com/kindlingai/tessera/commit/fb30263867233b881e7a01a1748194ffb891a6b4))
* **build:** fix fixture test timeouts for eg2 and klein flow ([#653](https://github.com/kindlingai/tessera/issues/653)) ([9fa34e2](https://github.com/kindlingai/tessera/commit/9fa34e226142758e3cff6eea635f68b9f3d8348a))
* **checkpoint:** read trellis weights directly into header-prefixed buffers ([#696](https://github.com/kindlingai/tessera/issues/696)) ([7581197](https://github.com/kindlingai/tessera/commit/758119798fa81ec46b5e4ef9839443da5aea8fcb))
* **device-linear:** add Blackwell 128x128 native MXFP8 MMA prefill kernel ([#762](https://github.com/kindlingai/tessera/issues/762)) ([413e55a](https://github.com/kindlingai/tessera/commit/413e55ab1e9a62616e46d81c7c861ca3b2d515a8))
* **device-linear:** add pre-rotated Blackwell mma_mx8 dense trellis prefill ([#678](https://github.com/kindlingai/tessera/issues/678)) ([e7960ae](https://github.com/kindlingai/tessera/commit/e7960ae2b9de0adca95d5dc1c68ad7c5943d0a12))
* **device-linear:** add widened 64x64 BF16 MMA stacked matmul prefill kernels ([#774](https://github.com/kindlingai/tessera/issues/774)) ([435da91](https://github.com/kindlingai/tessera/commit/435da917f146008fb1df523792a4281973fe9a50))
* **device:** add 64x64 staged-X prefill kernel for MXFP8 matmul ([#639](https://github.com/kindlingai/tessera/issues/639)) ([cf0f441](https://github.com/kindlingai/tessera/commit/cf0f44129c8adef9da7eb441f56c4af3258b852b))
* **device:** add Tensor-Core BF16 Lightning Indexer rule for CUDA ([#632](https://github.com/kindlingai/tessera/issues/632)) ([a8ad2e6](https://github.com/kindlingai/tessera/commit/a8ad2e69d1364dc2fe2dd6effe85605ac297a032))
* **device:** double P2P slot size to 16 MiB for 1-chunk FP8 all-reduce ([#773](https://github.com/kindlingai/tessera/issues/773)) ([4f43b09](https://github.com/kindlingai/tessera/commit/4f43b0900b9e0abd2a222101029bdaabbeef7e38))
* **device:** double-buffer MLA KV with cp.async and fuse 512-dim slice ([#780](https://github.com/kindlingai/tessera/issues/780)) ([bc08e40](https://github.com/kindlingai/tessera/commit/bc08e40f27b20ac7142ab3f90abfdfc0ceeddfa7))
* **device:** fuse row-batch permute and slice views into stacked matmul ([#764](https://github.com/kindlingai/tessera/issues/764)) ([bd9ec0b](https://github.com/kindlingai/tessera/commit/bd9ec0b4638d7af403f44bef676c7c84b4385320))
* **device:** pipeline and vectorize persistent grid sums over depth 4 ([#695](https://github.com/kindlingai/tessera/issues/695)) ([001333e](https://github.com/kindlingai/tessera/commit/001333e2cf7e281d4a36f8a709d2157665eedad4))
* **device:** support ring-buffer KV caches in CUDA MLA and GQA attention ([#776](https://github.com/kindlingai/tessera/issues/776)) ([ba9fec5](https://github.com/kindlingai/tessera/commit/ba9fec50a6e3259ad0368c5a11df95e089d0aebf))
* **embed:** preserve compact checkpoint pins and fix turned kernel row-count collisions ([#719](https://github.com/kindlingai/tessera/issues/719)) ([31dfa32](https://github.com/kindlingai/tessera/commit/31dfa32a38d31f0cd6977aa09c8ca2e21a5dc03e))
* **engine:** broadcast and upload only dirty page-table ranges ([#708](https://github.com/kindlingai/tessera/issues/708)) ([d7e482e](https://github.com/kindlingai/tessera/commit/d7e482e3cd8e97cb04e8f4c0aaa6e9ef9522b27e))
* **engine:** bucket prefill rows in steps of 64 up to 512 ([#665](https://github.com/kindlingai/tessera/issues/665)) ([2c4a368](https://github.com/kindlingai/tessera/commit/2c4a368497c2bdcafd2ebc79528b960f90e9c1da))
* **engine:** grow paged KV slots once per batch instead of per row ([#697](https://github.com/kindlingai/tessera/issues/697)) ([b345b95](https://github.com/kindlingai/tessera/commit/b345b95459f6cb7b981f081bf385642470d131eb))
* **engine:** skip the output head on prefill chunks whose pick is dropped ([#669](https://github.com/kindlingai/tessera/issues/669)) ([bbe3bb6](https://github.com/kindlingai/tessera/commit/bbe3bb6d6f5cff24b463c1efd5d977dd82781ea9))
* **glm53-moe,gpukit:** use Blackwell mma_mx8 FP8 Tensor Cores for MoE prefill ([#675](https://github.com/kindlingai/tessera/issues/675)) ([5ba9f05](https://github.com/kindlingai/tessera/commit/5ba9f05c64cf6920995033dbc41569568a151066))
* **glm53-moe:** coalesce fc2_pf writes, fuse output turn, and widen route_pf ([#779](https://github.com/kindlingai/tessera/issues/779)) ([c25d411](https://github.com/kindlingai/tessera/commit/c25d411dd92b9a269bd17ded00c1d67cb0ea3ed5))
* **glm53-moe:** coalesce prefill FC2 partial stores through shared memory ([#760](https://github.com/kindlingai/tessera/issues/760)) ([9298388](https://github.com/kindlingai/tessera/commit/929838861f48f08c6f80d79f4915a7b2a8471eae))
* **glm53-moe:** fuse 16x256 BF16 prefill router and k2 hot dispatch ([#674](https://github.com/kindlingai/tessera/issues/674)) ([a99e7f8](https://github.com/kindlingai/tessera/commit/a99e7f84bbf218125a51a4d64c727d29615c1d0d))
* **glm53-moe:** pre-turn MXFP8 activations once per slot for prefill fc1 ([#712](https://github.com/kindlingai/tessera/issues/712)) ([f17ab8d](https://github.com/kindlingai/tessera/commit/f17ab8d87a6c90a996b2bd6119110af377fbe435))
* **glm53-moe:** support 2048-row prefill with 64-token slots and fused fc1_pf ([#661](https://github.com/kindlingai/tessera/issues/661)) ([c337b4b](https://github.com/kindlingai/tessera/commit/c337b4b8bb624777731a88e65f7ba8eac966771a))
* **glm53-moe:** support 512 rows and 32-token NT=4 slots for prefill ([#641](https://github.com/kindlingai/tessera/issues/641)) ([d6ce02e](https://github.com/kindlingai/tessera/commit/d6ce02e71b11d9557b53177bb5f285da266e4407))
* **glm53-moe:** tile fc1 and fc2 over 16-token dual slots for prefill ([#635](https://github.com/kindlingai/tessera/issues/635)) ([4944295](https://github.com/kindlingai/tessera/commit/494429597920f4c5093824be020ac41b8e90dad4))
* **gpukit,run,kv:** batch KV page transfers over pinned async DMA ([#765](https://github.com/kindlingai/tessera/issues/765)) ([60c9d7e](https://github.com/kindlingai/tessera/commit/60c9d7e98d857b880dfed38799a810a8214b8668))
* **kernels:** cache pass-1 loads in registers for lane and block RMS norm ([#751](https://github.com/kindlingai/tessera/issues/751)) ([fed8267](https://github.com/kindlingai/tessera/commit/fed82671a73efe96c588a3385914edaee656f86c))
* **kernels:** enable vectorized x4 strided views for narrow float forms ([#753](https://github.com/kindlingai/tessera/issues/753)) ([e0d64bd](https://github.com/kindlingai/tessera/commit/e0d64bdd20e6ec7ce7a9af5e842c9d967edf0992))
* **kernels:** use 11-bit atomic shared histograms in radix_top_k ([#754](https://github.com/kindlingai/tessera/issues/754)) ([43c2781](https://github.com/kindlingai/tessera/commit/43c27815ae8aa516abee1fce9a08aae55f96508c))
* **kv,engine:** prioritize and promote hot and shared pages in TIER_HOST ([#775](https://github.com/kindlingai/tessera/issues/775)) ([8e8f0d8](https://github.com/kindlingai/tessera/commit/8e8f0d86a1e53b2d37326a78d4c61d4ef61b3fd5))
* **kv:** index retained prefixes in a compressed chunk trie ([#707](https://github.com/kindlingai/tessera/issues/707)) ([518c718](https://github.com/kindlingai/tessera/commit/518c7181b8779c441bf1b7c1d751ceb9aa95100f))
* **kv:** track active and reclaimable page counts in O(1) ([#698](https://github.com/kindlingai/tessera/issues/698)) ([b3b49ad](https://github.com/kindlingai/tessera/commit/b3b49ad0697f5c50f44c2ba79a5cbac450587612))
* **linear:** add Metal tile-streaming trellis decode and MMA prefill kernels ([#704](https://github.com/kindlingai/tessera/issues/704)) ([df0b58a](https://github.com/kindlingai/tessera/commit/df0b58a638d6da1f4896856b29108f79f67089c9))
* **lower:** check the grid only for each node's winning cover ([#677](https://github.com/kindlingai/tessera/issues/677)) ([ad462cc](https://github.com/kindlingai/tessera/commit/ad462ccbd768241050caa5cd6c35ed1e33ce8bd3))
* **lower:** close rotated matmul chains before elementwise fusion ([#763](https://github.com/kindlingai/tessera/issues/763)) ([5b2d1e4](https://github.com/kindlingai/tessera/commit/5b2d1e42ba1394be1af62a3f72416fbd2dee7df2))
* **lower:** use ring-buffer KV caches for sliding-window attention ([#732](https://github.com/kindlingai/tessera/issues/732)) ([f0c5586](https://github.com/kindlingai/tessera/commit/f0c5586f5719a9ab3bba3722f7aa164da3b1843c))
* **p2p:** add 16-byte wire transfers and 4-rank reduce-scatter/all-gather ([#626](https://github.com/kindlingai/tessera/issues/626)) ([4afc868](https://github.com/kindlingai/tessera/commit/4afc868145f1248da4a5226e9e2e3876213cc651))
* **p2p:** pack FP8/BF16 chunks per slot and tune scatter grid ([#671](https://github.com/kindlingai/tessera/issues/671)) ([6c19f09](https://github.com/kindlingai/tessera/commit/6c19f0933f977f49f8eac3cff8e1fd8c20604b4f))
* **prefill:** raise FAST_MAX_ROWS and wide block norm cap to 2048 ([#670](https://github.com/kindlingai/tessera/issues/670)) ([87d29ff](https://github.com/kindlingai/tessera/commit/87d29ff0137530f60bf9a211289c4565df85e55c))
* **rules:** extend fast_mla_attend, block norm, and fast_mm to prefill batches ([#622](https://github.com/kindlingai/tessera/issues/622)) ([75e1e27](https://github.com/kindlingai/tessera/commit/75e1e2729d82a7f1b1f2276a91a23a7ff92c2bf8))
* **serve:** pre-warm prefill and decode plans on all ranks at boot ([#749](https://github.com/kindlingai/tessera/issues/749)) ([08909cb](https://github.com/kindlingai/tessera/commit/08909cbb9f7f9bdaf8396629788175b523848bd2))

## [0.4.4](https://github.com/kindlingai/tessera/compare/v0.4.3...v0.4.4) (2026-11-25)


### Features

* **bundle:** pick built-in response templates by chat template, GGUF included ([#583](https://github.com/kindlingai/tessera/issues/583)) ([ff792a7](https://github.com/kindlingai/tessera/commit/ff792a7dd0f40640e3725a77f13d1fd33fc993eb))
* **checkpoint:** support manifests on remote HTTP exlr8 releases ([#610](https://github.com/kindlingai/tessera/issues/610)) ([18b69a0](https://github.com/kindlingai/tessera/commit/18b69a0e653ce3a20a18167e46efc171142cb81f))
* **cli:** serve the commands and tasks as MCP tools over stdio ([#617](https://github.com/kindlingai/tessera/issues/617)) ([209bc3c](https://github.com/kindlingai/tessera/commit/209bc3c4f049270d35831514471c3e77611716dd))
* **device:** add grouped SYRK and BF16 routed-expert kernels ([#600](https://github.com/kindlingai/tessera/issues/600)) ([6bc90ba](https://github.com/kindlingai/tessera/commit/6bc90ba0b2c60668d68ed57952ac88b5374c91dc))
* **engine:** interleave chunked prefill with active decode in BatchMtp ([#611](https://github.com/kindlingai/tessera/issues/611)) ([08c93bd](https://github.com/kindlingai/tessera/commit/08c93bd661c75de71f73da182218c734190e1329))
* **graph:** add Role::Calib taps to MLA and Qwen4 MoE layers ([#598](https://github.com/kindlingai/tessera/issues/598)) ([2c909be](https://github.com/kindlingai/tessera/commit/2c909be730d513a329687324f8c6a2a9877d9608))
* **hessians:** add Hessian file writers and the host calibration driver ([#601](https://github.com/kindlingai/tessera/issues/601)) ([47dcb31](https://github.com/kindlingai/tessera/commit/47dcb31698ff94b06b2ffd6f4c15a7b148d25d34))
* **hessians:** add the CUDA runner, kernel bench and parity gate ([#590](https://github.com/kindlingai/tessera/issues/590)) ([7b6d470](https://github.com/kindlingai/tessera/commit/7b6d4700c140d1ef92974bfa19d554dad0d339fe))
* **kv:** support shared paged KV pool capacity via --kv-cache-tokens ([#608](https://github.com/kindlingai/tessera/issues/608)) ([6009d0d](https://github.com/kindlingai/tessera/commit/6009d0df3fd89ec99e538465f61c1b110b523141))
* **serve:** forward clear_thinking chat_template_kwargs ([#613](https://github.com/kindlingai/tessera/issues/613)) ([51ac85f](https://github.com/kindlingai/tessera/commit/51ac85f1a4ba867eac2d642af38208b90a8934b6))


### Bug Fixes

* **device:** keep NaN and one overflow rule for FP16 sum wires ([#616](https://github.com/kindlingai/tessera/issues/616)) ([8a69c2c](https://github.com/kindlingai/tessera/commit/8a69c2c2a07c2238960a1fcb88db32595c3e7087))
* **docker:** install libibverbs runtime and providers in GPU images ([#609](https://github.com/kindlingai/tessera/issues/609)) ([4c679f5](https://github.com/kindlingai/tessera/commit/4c679f500e212158f823200acd963087e3bd058b))
* **graph:** shard residual matmuls read through row gather after trim ([#615](https://github.com/kindlingai/tessera/issues/615)) ([ecd205a](https://github.com/kindlingai/tessera/commit/ecd205a2f8c175775548dc952123814359499781))
* **lower:** keep MoE residual stages in the pinned router form ([#599](https://github.com/kindlingai/tessera/issues/599)) ([c3fbbaa](https://github.com/kindlingai/tessera/commit/c3fbbaa9867b79c9c0f15607dee852bee65ed3cc))
* **recipe:** fetch exlr8 expert widths required by manifest ([#612](https://github.com/kindlingai/tessera/issues/612)) ([224b4fa](https://github.com/kindlingai/tessera/commit/224b4fae5271e7f62d5e1526339306b96b5d4995))


### Performance

* **device:** add cross-CTA split-K for narrow BF16 Tensor-Core matmuls ([#602](https://github.com/kindlingai/tessera/issues/602)) ([da9bea6](https://github.com/kindlingai/tessera/commit/da9bea63af09235238bc80a437430e0a0342efcd))
* **device:** add FP16 wire transport for P2P all-reduce ([#595](https://github.com/kindlingai/tessera/issues/595)) ([fb0756c](https://github.com/kindlingai/tessera/commit/fb0756c92a84a9f1c48e1ab1988b1c08aef1c13a))
* **device:** add opt-in BF16 wire transport for P2P all-reduce ([#592](https://github.com/kindlingai/tessera/issues/592)) ([7ef5bff](https://github.com/kindlingai/tessera/commit/7ef5bfff4711987533f16c186a2028e0559f9944))
* **device:** add Tensor-Core grouped-Q split-K GQA attention for head_dim 128 ([#605](https://github.com/kindlingai/tessera/issues/605)) ([79341eb](https://github.com/kindlingai/tessera/commit/79341eb0d6199ed19c785e761a0cb15343bfd96a))
* **device:** add Tensor-Core grouped-Q split-K MLA attention kernel ([#587](https://github.com/kindlingai/tessera/issues/587)) ([a1c59af](https://github.com/kindlingai/tessera/commit/a1c59afbf050e8328b615efa9a95996b8463150e))
* **device:** use 16x16 BF16 Tensor-Core MMA for stacked_lanes ([#603](https://github.com/kindlingai/tessera/issues/603)) ([dc2113e](https://github.com/kindlingai/tessera/commit/dc2113eebf75f6b8684b483f796fabc9f70d7f1f))
* **device:** use 16x32 BF16 Tensor-Core MMA for stacked_wide ([#594](https://github.com/kindlingai/tessera/issues/594)) ([b6ac50c](https://github.com/kindlingai/tessera/commit/b6ac50c858e5f65daa596b88c572cdeebdb4a32f))
* **device:** vectorize MLA FP8 KV loads, use __expf, and cut barriers ([#597](https://github.com/kindlingai/tessera/issues/597)) ([7f68235](https://github.com/kindlingai/tessera/commit/7f68235dab4c68be34488faae2f3dcfacce12b0f))
* **device:** widen MXFP8 split-K to N&lt;4096 and add r16 split-K ([#591](https://github.com/kindlingai/tessera/issues/591)) ([02a4074](https://github.com/kindlingai/tessera/commit/02a407451551ad4eeb9e698ed092ddf63153e0f3))
* **engine:** wire DFlash selector log-probs into SpecLen confidence buckets ([#588](https://github.com/kindlingai/tessera/issues/588)) ([4416f68](https://github.com/kindlingai/tessera/commit/4416f68fecb917dda068d461a9a747cc60346192))
* **glm53-moe:** use Tensor-Core split-K and register top-k in glm53_route ([#607](https://github.com/kindlingai/tessera/issues/607)) ([de386a0](https://github.com/kindlingai/tessera/commit/de386a0053b759c12c0ef0ca0ffad4f248d81e4d))
* **kernels:** cache pass-1 sums in registers for add_rms_norm ([#604](https://github.com/kindlingai/tessera/issues/604)) ([c1e4ef8](https://github.com/kindlingai/tessera/commit/c1e4ef8f2c4be8df6e867653c05678400995c69d))
* **kernels:** parallelize argmax reduction across 256 threads per row ([#589](https://github.com/kindlingai/tessera/issues/589)) ([3f70bb6](https://github.com/kindlingai/tessera/commit/3f70bb6aca3ac6b63213bb85cee46ca9bdd95407))
* **kernels:** parallelize chunk_top across 128 threads and cache merge_top in shared memory ([#606](https://github.com/kindlingai/tessera/issues/606)) ([61c163a](https://github.com/kindlingai/tessera/commit/61c163ac80c15889246c19f8edb3a5ec1e693819))

## [0.4.3](https://github.com/kindlingai/tessera/compare/v0.4.2...v0.4.3) (2026-11-25)


### Features

* **attention:** fuse Lightning Indexer scoring over kept keys ([#553](https://github.com/kindlingai/tessera/issues/553)) ([3e875ea](https://github.com/kindlingai/tessera/commit/3e875ea1c0e6e82b52ba08d77b51bacc8f3e8ed9))
* **attention:** support narrow bf16 and fp8 KV in listed attention ([#557](https://github.com/kindlingai/tessera/issues/557)) ([8aa647e](https://github.com/kindlingai/tessera/commit/8aa647e0ef28a554379d6b3df7a11a25f7168e39))
* **bundle:** add Qwen3 and Qwen3.5 tool calling ([#572](https://github.com/kindlingai/tessera/issues/572)) ([c982121](https://github.com/kindlingai/tessera/commit/c982121380363b289bb2383984c5d623fe24d050))
* **calibrate:** check device kernels against the host and fallbacks ([#556](https://github.com/kindlingai/tessera/issues/556)) ([115be99](https://github.com/kindlingai/tessera/commit/115be99d5991d93b9f2598ba6001f7af3f8fb844))
* **checkpoint:** add quantization_config tensor-pairing adapter ([#544](https://github.com/kindlingai/tessera/issues/544)) ([a06433b](https://github.com/kindlingai/tessera/commit/a06433bc47a4ab0274ec0ba34fa3cb74cd8683af))
* **cli:** route a bare prompt through Gemma to a tesserax command ([#563](https://github.com/kindlingai/tessera/issues/563)) ([7b51496](https://github.com/kindlingai/tessera/commit/7b51496f9f2d20eb9a8ce235e5ee7f9dd97bbf98))
* **cli:** run routed tasks in-process and answer from their results ([#586](https://github.com/kindlingai/tessera/issues/586)) ([71ecb20](https://github.com/kindlingai/tessera/commit/71ecb20d72f0d87ca179441be0c00f1949f8db0e))
* **kernels:** add radix-select large-k TopK kernel ([#559](https://github.com/kindlingai/tessera/issues/559)) ([31e4a6c](https://github.com/kindlingai/tessera/commit/31e4a6ccacc796839c65a9537ad7a8c38f422231))
* **kernels:** fuse residual add and RMSNorm with multi-output lowering ([#569](https://github.com/kindlingai/tessera/issues/569)) ([85bd1f9](https://github.com/kindlingai/tessera/commit/85bd1f9469b3da46b754299305e417e5e28d146d))
* **lint:** let spec files hold near-copies of each other ([#524](https://github.com/kindlingai/tessera/issues/524)) ([1a37c5e](https://github.com/kindlingai/tessera/commit/1a37c5efd2d24597a1c042ba2eef206346090347))
* **serve:** add --kv-dtype flag and merge recipe float pins ([#564](https://github.com/kindlingai/tessera/issues/564)) ([c69f751](https://github.com/kindlingai/tessera/commit/c69f751dbcd209737a39665d428204eb358e97bc))
* **serve:** add DeepSeek V3 tool calling ([#573](https://github.com/kindlingai/tessera/issues/573)) ([a422cea](https://github.com/kindlingai/tessera/commit/a422cea70a5e931bde4705d1e058935d754dafdf))
* **serve:** add generic response-template tool calling ([#561](https://github.com/kindlingai/tessera/issues/561)) ([b0b58be](https://github.com/kindlingai/tessera/commit/b0b58be5f959a9524e47bf24d6f6119883e29264))
* **serve:** add GLM 5.3 tool calling ([#574](https://github.com/kindlingai/tessera/issues/574)) ([180eb95](https://github.com/kindlingai/tessera/commit/180eb95ec143c182e8deb3702cc691e2c3118769))
* **serve:** add SmolLM2 tool calling through a recipe ([#575](https://github.com/kindlingai/tessera/issues/575)) ([5ec1630](https://github.com/kindlingai/tessera/commit/5ec16305ee392cdd3ee89051252efaca71d5b0cc))
* **serve:** add tool calling for Granite ([#576](https://github.com/kindlingai/tessera/issues/576)) ([6229aee](https://github.com/kindlingai/tessera/commit/6229aeeb83fa894d100eea141364b8e6649f3a03))


### Bug Fixes

* **bundle:** strip regex thinking openers from reasoning ([#566](https://github.com/kindlingai/tessera/issues/566)) ([42c4197](https://github.com/kindlingai/tessera/commit/42c41973b446939b86de410976baec8f805ff3a0))
* **device:** leave bf16 GEMV widths off 256 to lanes ([#546](https://github.com/kindlingai/tessera/issues/546)) ([76fab3a](https://github.com/kindlingai/tessera/commit/76fab3a5abbb90dc4c54fe24aeeebe8549218e7f))
* **lower:** plan guessed GPU devices on the runtime's platform ([#554](https://github.com/kindlingai/tessera/issues/554)) ([64f9f5d](https://github.com/kindlingai/tessera/commit/64f9f5d8e7515279a2e3a828877879679bb4d480))
* **plan:** price fast_gemv, fast_stacked and stacked launches ([#571](https://github.com/kindlingai/tessera/issues/571)) ([0dd1409](https://github.com/kindlingai/tessera/commit/0dd1409888d0303374886aab958ee72c5e4b0649))
* **qwen4_exp:** size the PLE hash from the checkpoint and open the release once ([#547](https://github.com/kindlingai/tessera/issues/547)) ([09377df](https://github.com/kindlingai/tessera/commit/09377df86f7ba1c45c0bdce86a4e4b2dca936cc5))


### Performance

* **device:** add recursive-doubling butterfly P2P all-reduce ([#567](https://github.com/kindlingai/tessera/issues/567)) ([2b03ab4](https://github.com/kindlingai/tessera/commit/2b03ab49a0e41f4152a282119dbf5cfe05baf707))
* **device:** add split-K for narrow MXFP8 small-batch matmuls ([#585](https://github.com/kindlingai/tessera/issues/585)) ([2effe5f](https://github.com/kindlingai/tessera/commit/2effe5fccf8e5ed6a6dcf252d3c45a659d3b6205))
* **device:** implement CUDA/HIP graph-capturable P2P all-gather ([#584](https://github.com/kindlingai/tessera/issues/584)) ([224f78a](https://github.com/kindlingai/tessera/commit/224f78aa6265951fc9a238fcc866bde23fbb0e79))
* **device:** make P2P all-reduce CUDA/HIP graph capturable ([#582](https://github.com/kindlingai/tessera/issues/582)) ([b691203](https://github.com/kindlingai/tessera/commit/b691203b19c85e2e36bace5098e6d8213c3f3beb))
* **device:** sum MCG trellis halves on the FMA pipe ([#555](https://github.com/kindlingai/tessera/issues/555)) ([da5bfd3](https://github.com/kindlingai/tessera/commit/da5bfd3e6e751a0904816d55222f052006c89ef2))
* **glm53-moe:** fuse plan into route and finish into fc2 ([#565](https://github.com/kindlingai/tessera/issues/565)) ([b1ac13a](https://github.com/kindlingai/tessera/commit/b1ac13a42b77dedef02e9ca827cc5038997f2897))
* **glm53-moe:** restore parallel finish and cache route scores in registers ([#580](https://github.com/kindlingai/tessera/issues/580)) ([c5e405b](https://github.com/kindlingai/tessera/commit/c5e405bf102adf99babe980d7070a0fecd1d23f6))

## [0.4.2](https://github.com/kindlingai/tessera/compare/v0.4.1...v0.4.2) (2026-11-24)


### Features

* **cli:** add tesserax --version and a teleport verb ([#529](https://github.com/kindlingai/tessera/issues/529)) ([f8446b9](https://github.com/kindlingai/tessera/commit/f8446b978260b5e4ae759c1d4e5b240d21510e0d))
* **deploy:** build the tesserax image for ROCm as well as CUDA ([#530](https://github.com/kindlingai/tessera/issues/530)) ([96e3665](https://github.com/kindlingai/tessera/commit/96e3665e568f5a8de9a9e1fda5e9b6a37ffa1f5b))
* **dflash:** add Qwen 3.8 melded spine and compressed drafter primitives ([#540](https://github.com/kindlingai/tessera/issues/540)) ([de9616c](https://github.com/kindlingai/tessera/commit/de9616c14f94a4e426ae6925d69810886bd4d518))
* **gpukit:** bind GPU threads and pinned allocations to local NUMA node ([#541](https://github.com/kindlingai/tessera/issues/541)) ([417db6f](https://github.com/kindlingai/tessera/commit/417db6fc0ac3f1b8670779aec3cd8b7402501d37))
* **lower:** add fast-path lowering diagnostics, CLI flag, and boot warning ([#523](https://github.com/kindlingai/tessera/issues/523)) ([8cb9c9a](https://github.com/kindlingai/tessera/commit/8cb9c9a598bbc95b6d2b478d8db4fe5a7bf97ed3))
* **maps:** task maps, a checker and a query command ([#520](https://github.com/kindlingai/tessera/issues/520)) ([ad98139](https://github.com/kindlingai/tessera/commit/ad98139d7ec6b4717aa81b14bb4685f3fb34f173))


### Bug Fixes

* **checkpoint:** decode exlr8 FP8_BLOCK and FP8_ROW in Release::packed ([#545](https://github.com/kindlingai/tessera/issues/545)) ([5f34e59](https://github.com/kindlingai/tessera/commit/5f34e59677b0e7ebb97953b823570e73636d89c2))
* **comm:** fast-fail and bound timeouts in TCP tests ([#537](https://github.com/kindlingai/tessera/issues/537)) ([b186ba4](https://github.com/kindlingai/tessera/commit/b186ba4d698ae6718a78042aeeec52ad0a668c9d))
* **engine:** start PLE context fresh when a slot is reused ([#532](https://github.com/kindlingai/tessera/issues/532)) ([9e33ad6](https://github.com/kindlingai/tessera/commit/9e33ad64439240962a95c34215ac50e202c0ef2d))


### Performance

* **calibrate:** skip known steps, cache source hashes, and optimize dev JIT ([#536](https://github.com/kindlingai/tessera/issues/536)) ([ee4352c](https://github.com/kindlingai/tessera/commit/ee4352cf5ed1e7982a6e6a6f3201e371b99fad29))

## [0.4.1](https://github.com/kindlingai/tessera/compare/v0.4.0...v0.4.1) (2026-11-24)


### Features

* **qwen4_exp:** serve Qwen3.8-Flash-Next EXLR8 with PLE store and CUDA MoE trellis ([#508](https://github.com/kindlingai/tessera/issues/508)) ([ce53018](https://github.com/kindlingai/tessera/commit/ce53018b45a5321371213e2352194aaced73d8a4))
