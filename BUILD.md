# 卫戍自动倒转助手 v2.12.1 源码

仅修复缺陷时沿用当前版本号。新增功能时才递增版本号，按 Vx.x 命名，不加中文版本后缀。

基于 [yuchenhub1/weishu-auto-assistant v2.11.2](https://github.com/yuchenhub1/weishu-auto-assistant/tree/v2.11.2) 的独立修改版。原始说明见 README.md，新增功能见 新版使用说明.md。内置图标、金币和数字识别模板取自用户提供的成品包。原程序授权见 LICENSE。源码包不分发个人配置或完整游戏录像，含用于识别的局部界面样本。

## 本地构建

使用 Windows x64、Python 3.12，Tk、Pillow、NumPy 与 OpenCV。建议在独立虚拟环境执行以下命令。

```powershell
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 pillow==12.3.0 pyinstaller==6.22.3
python -m unittest discover -v
python -m PyInstaller --noconfirm .\folder.spec
```

也可运行 python auto_clicker.py。源码包不含个人 config.json，需自行设置或复制成品包的 config.json 与 templates。启动成品前请关闭旧版。

## v2.12.1 主页设置迁移

主页和启动引导在 workspace_ui.py 中共同调用 profiles.export_settings 和 profiles.import_settings。设置包沿用 weishu-profile/1，ZIP 内以 config.json 描述引用的模板。内置数字和默认金币模板由目标程序提供。core.py 的独立参数检查允许未标定的设备先导入配置。快速复测可在源码目录运行 python -m unittest test_settings219 test_parameters219 test_profiles test_profile_recovery218。完整成品另附一份从出厂配置导出的「随包默认设置.zip」。源码目录中没有个人模板和配置。

## v2.12.0 同版本修复

以[本次修复](本次修复.md)为准。shop_import.py 按原图像素保存姓名和盟约，shop_cursor.py 只阻止遮挡时的自动刷新。fund_glare.py 处理高光下的金额补读。重新构建时使用当前源码目录与 assets 全部文件，勿复用其他构建目录中的旧模型。五区模型只校准备战宽度输出，复现步骤和模型校验值见[五区标定微调](docs/v2.12.0/备战/五区标定微调.md)。一般打包无需运行训练脚本。

## v2.12.0 离线验证

- 在源码包根目录执行 `python -m unittest discover -v`。使用 Python 3.12，含 Tk 和 SQLite。推荐 OpenCV 4.12，录像解码使用随包 FFmpeg 和单个解码线程。界面测试需要 Windows 交互桌面，禁止实际输入并使用临时配置。
- `python bench_short_purchase.py` 执行短时购入对照中的当前版本。基于内存模拟的时间不代表实际显卡或网络延迟。
- `workspace_tools.py` 接入速度、录像、素材、方案与诊断开关。`runtime_metrics.py` 和 `metrics_export.py` 提供进度与导出。`bench_status.py`、`slot_protection.py` 负责十格和保护逻辑。`safe_resume.py` 只处理空闲时的有限复核。
- `miss_tracker.py` 只在后台复查。`transaction_replay.py` 的异常记录监听器不对离线工具生效。`video_test.py` 使用临时 SQLite 记录录像明细。离线读片不连接游戏。
- `profiles.py` 管理方案，`materials.py` 与 `materials_ui.py` 管理补充图片。见[素材包规范](docs/v2.12.0/素材/说明.md)。

## 实现

- core.py 管理配置、两个领奖入口、截图时序、中止条件及售后复核。旧配置未定义 reward_auto_sell 时默认关闭。reward_boxes 为按 1920×1080 归一化的十组 [x, y, 宽, 高]。手动校正和默认格位都通过 Layout 转换到窗口坐标。
- reward_bench.py 提取等阶标与本体特征，验证唯一新增格和售后恢复。bench_editor.py 负责 ONNX 推理、格位推算和人工编辑。auto_clicker.py 提供两个入口按钮和配置持久化。
- assets/bench_yolo.onnx 为单类别、单锚框的轻量 YOLO 风格网格检测器。输入为归一化后的 640×96 BGR 备战区，输出为 5×6×40，依次给出物体置信度、中心偏移、宽高对数。用 OpenCV DNN 执行，不需要 PyTorch 或网络。
- train_bench.py 是可选训练脚本。复训需另外安装 torch 2.6.0、onnx 1.17.0，提供 1920×1080 客户区图片，左起 1、2、3、8、9、10 格有人，其余为空。其他布局请先对应修改训练脚本的标注。运行 python train_bench.py clean.png 1200 refs 会覆盖 assets/bench_yolo.onnx。train_rows.py 使用 903 套外观替换原横条目标，另保留 109 套用于验证。
- test_reward.py、test_extra.py、test_calibration.py 使用假后端和合成数据，不向游戏发送输入。开发时另用两张本地画面测试，并对第一张做 120 次模拟新增。两张原图均未随包交付。

## 五区模型

regions.py 通过 OpenCV DNN 加载 assets/regions_yolo.onnx。它将客户区下方 640/1080 的图像归一化为 384×128 BGR。五类各有置信度、中心偏移和宽高回归量，输出为 25×8×24。region_editor.py 实现对角点编辑、放大预览和人工补框。资金区域由数字的最小包围框向外扩至至少两位的宽度。配置中的 refresh_box_size 用于重开校正窗口，follow_money_digits 打开运行时数字定位。

可选训练使用 python train_regions.py annotated.png clean.png 1050 refs，依赖与 train_bench.py 相同。两张训练图需符合脚本开头的裁剪和标注，替换时应同步修改。原始标注来自用户提供的桌面截图，游戏客户区左上角为 (1, 42)，大小 1920×1080，资金为 21。第二张图中资金为 34。训练图不随源码包提供，程序已带训练好的权重。

## 战斗正面图像特征

assets/front_index.npz 随源码和程序提供。front_library.py 用 SIFT 提取局部特征，先通过 FLANN 寻找候选，再按描述子距离与方向、缩放、脚底位置、独立匹配点验证。reward_bench.py 在备战区归一化后逐格匹配。出现置信度接近的候选时不输出姓名。商店仍使用原模板。

原始模型压缩包单独提供，包含 PRTS 来源清单、原文件、静态正面参考图和 SHA256SUMS.txt。解压后可在源码目录运行以下命令重建索引，将路径改成实际解压目录。

```powershell
python index_front.py .\PRTS\full.json .\PRTS\refs .\poses\p1 .\poses\p2
```

索引按 full.json 的顺序保存。每个条目对应 refs 下同一模型 ID 的 216×194 RGBA 图像。程序不加载原始骨骼或动画，运行时也不需要 Spine。游戏资源版权归原权利人所有，不适用本项目代码许可。

## 离线复核

可运行 python verify_refs.py .\PRTS 逐项检查预期外观组。脚本在更换背景、缩放和裁切后，用建库参考图本身检索索引。1,012 套外观按 999 组复核，跨模式的同形或近似外观优先沿用卫戍名称，保留每套原始特征。这个结果不代表实战准确率。

离线截图回放覆盖 1080p 与 1440p、同名干员重复出现、等阶标遮挡、待机姿态变化、双新增以及旧格换人。回放通过模拟后端记录鼠标和按键，未操作游戏。


## 新版复核

- 额外两个待机相位的静态参考图单独在「待机姿态参考图.zip」中提供，解压至 poses。程序启动不依赖原始模型或运行库。前述重建命令同时写入 front_index.npz 和 front_poses.npz。python verify_refs.py ./PRTS ./poses/p1 ./poses/p2 可自检三个相位。
- 备战模型训练 14,400 行，五区模型训练 12,600 幅增强图。regions_base.onnx 是上一版网络，仅在新网络漏检时补齐缺失类。python check_detectors.py annotated.png clean.png holdout.jpg refs 检查三份本地截图和留出的合成样本。截图需符合脚本输入约定。
- viewport.py 把相对窗口的配置尺寸 calibration_size 映射到真实客户区，并反向归一化截图。未携带此字段的旧设置维持原行为，重新保存五区后记录尺寸。该设置不影响绝对坐标模式。
- reward_flow.py 判断两格合一和历史可信度。core.py 根据领取顺序控制多次晋级，独立确认后按键。diagnostics.py 存储奖励失败记录和显示非模态窗口。test_flow.py 对恢复、连锁、遮挡、缩放和误售保护做离线回放。python test_diagnostics.py --window 另测界面。
- 模型自检仅验证检索流程，不是准确率评估。用第四个待机相位做中度遮挡模拟，1,012 项中 1,009 项返回正确组，3 项放弃。参考图来自同一批模型，训练与验证中只有少量不同的真实背景。需以真实对局检验连续时序。

## 实战样本

assets/gameplay.npz 是录像实战特征。index_gameplay.py 中逐条记录零基帧号、从 1 起算的格号及外观。运行时只使用描述子与坐标，不读取视频。构建时先用三姿态全库独立核对标签，筛出与干员本体几何对齐的局部特征，并剔除等阶标、币槽及部分指针区域。匹配时检查独立位置数量、空间分布、平移、缩放和竞争外观。

可使用附带的单格样本压缩包或原始 MP4 重建。两条命令任选其一，samples 指含 f 开头的 PNG 文件的文件夹。

```powershell
python index_gameplay.py --folder samples
python index_gameplay.py --video "2026-12-29 22-11-14.mp4" --folder samples
```

视频清单对应 1920×1080、约 60 fps、16,195 帧的指定文件。不会自动给其他视频生成标签。修改清单后要重新人工复核样本和更新回归断言。验证片段为 90 至 145 秒，所用 33 帧中有 201 个干员格和 129 个空格。选取备战区无遮挡的画面，镜头切走时另测误报。相邻画面和同一对局中的样本高度相关，不能据此推断全游戏泛化精度。

## 图鉴版回归

- 原始录像不随包提供。用同一份录像执行 python evaluate_coins.py "原始录像.mp4" 和 python evaluate_shop.py "原始录像.mp4" 即可写出明细表。为保留随包结果，请在命令最后另指定 CSV 输出路径。金币时间和人工标注见 test_coin_vision.py 与 coin_holdout.txt，商店主测和追加样本分别为 shop_labels.txt 与 shop_extra.txt。追加复测仅用全部头像模式。
- coin_vision.py 识别币沿或上部纹理，coin_temporal.py 只提供候选，coin_probe.py 执行单击和恢复检查，coin_feedback.py 分开识别选中和拖拽状态。单击图和拖动图均来自用户素材。test_catalog.py 只使用模拟后端。
- shop_yolo.py 读取单类 ONNX，avatar_match.py 进行粗匹配和偏移复核，model_picker.py 管理预览与选取。prts_catalog.py 从 assets/prts_images.zip 读取正面图、头像和来源清单。导出 PNG 内的 PRTS_front 是模型键，读取时核对已有三姿态库索引。模型与头像资源来自 PRTS，相关图像版权归原权利人所有。

## V2.12

coin_decision.py 负责两帧按格放行和风险分类。coin_temporal.py 保留给历史复测。用 python evaluate_speed.py "原始录像.mp4" 与 python evaluate_roster.py "原始录像.mp4" 复算两份表。fund_cycle.py 处理资金状态和余牌清理，fund_picker.py 管理阈值与分组。stack_cards.py 预读 15 张卡面及对应模型，并只导出选中的模板。stack_picker.py 提供批量选择。test_v212.py 包含边界、分组、选中失败与模拟引擎测试。

## V2.13

stack_cards.PACT_GAINS 记录获得时可叠加的盟约。stack_picker 按字体实际宽度排列卡片。fund_picker 根据复选框状态与输入的上下限更新说明。购买、出售与识别流程沿用 V2.12。

## V2.14

资金读数使用 regions.money_capture_box 与 core.read_money_amount。运行 python -m unittest test_funds214 -v 检查手动框、宽数字、强光、暗场、无效画面、缩放和模拟预览。tests/funds.npz 只含本次预览数字和录像资金区的局部样本，不需要连接游戏。

## V2.15

使用 Windows 中文字体。run_session.py 管理本次持有记录、目标与购买过滤。fund_guard.py、sale_identity.py、shop_recovery.py 提供独立核验。pacts.py 读取顶部盟约并控制拖动。strategy_ui.py 与 dashboard215.py 为新增界面。tests 下的 npz 为本地回归小样本，构建发布程序时只需随 spec 打包 assets。运行 python -m unittest discover -v，测试均采用离线画面或模拟输入。

## V2.16 截图测试

game_ui.py 按五个间隙的双边缘拟合 90% 与 100% 两个假设。game_ui.active 在运行线程或测试线程内独立保存，任务结束后还原。shop_names.py 只对内置文字匹配做比例换算。screen_test.py 只分析 RGB 数组，screen_panel.py 管理 Tk 控件、后台分析和 PNG 导出。完整标注图使用系统自带的微软雅黑字体。

## v2.12.0 启动、回放和打包

workspace_ui.py、workspace_art.py 负责主窗口与引导。startup_check.py 只检查本地资源，后台结果由 Tk 主线程接收。screen_panel.py 支持原图校正和导出。配置 coin_fast_drag 为真时启用快速投币，未指定时兼容旧速度。core.reward_pending 仅用于阻止普通操作，选择奖励仍需严格的三个零费标志。

folder.spec 生成 dist 下的「卫戍自动倒转助手」目录。必须保留其中的 _internal 文件夹。需要原先的单文件方式时，可改用 卫戍自动倒转助手.spec。另将 从零开始配置.html、新版使用说明.md、实测报告.md、识别验证报告.md、TODO.md、docs、LICENSE、THIRD_PARTY_NOTICES.txt 和 config.example.json 复制到 EXE 所在目录。若使用已有设置，应成套复制 config.json 与 templates。本包保留快速投币，随包配置将 strategy.initial 设为 false 来保护旧牌。不要把私人配置或录像提交到源码仓库。

复测时从解压后的源码根目录运行。用实际录像与成品目录替换下面的示例位置，输出使用空目录。第一个脚本按长片等分 128 段回放，第二个脚本使用本次指定短片的帧号，将时间推进交给模拟时钟。均不连接游戏。输出耗时取决于机器负载。

```powershell
python replay_screens.py '原始长片.mkv' '卫戍自动倒转助手-v2.12.0' '回放结果'
python replay_last_coin.py '原始短片.mp4' 0
python replay_last_coin.py '原始短片.mp4' 1
```

AUTO_CLICKER_SMOKE_TEST_MS 仅供隔离验证，设置为毫秒数后跳过全局热键注册并到时自动退出。正常使用时请不要设置该变量。
