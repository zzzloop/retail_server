# 机器人零售服务器

服务器提供顾客页面、管理员页面、Qwen 意图解析、商品配置和订单记录。使用 Python 3.10+，从本目录运行。

工控机程序见 [retail_robot](https://github.com/zzzloop/retail_robot)。

    python -m pip install -r requirements.txt
    python main.py

默认端口为 28641。启动终端会打印访问地址和本次生成的管理员口令。管理员用户名默认是 admin。顾客页面位于首页，管理员页面位于 /admin。工控机在运行且可接单时才可提交订单。

## Qwen 模型放置和启动

推荐把完整的 Hugging Face 格式 Qwen3-4B 模型放在服务器的 retail_server/models/Qwen3-4B/。该目录应直接包含模型的 config.json、tokenizer 文件和权重文件。模型已经放在服务器其他位置时，直接在启动命令中使用其绝对路径。

在服务器准备支持 Qwen 的 vLLM 环境。从 retail_server 目录启动模型服务。

    vllm serve ./models/Qwen3-4B --served-model-name Qwen3-4B --host 127.0.0.1 --port 28642

在 Web 环境中可以先单独调用真实 Qwen，复核意图和最终的训练指令。这个命令直接查询 qwen.url，独立于 llm_mode，完成后退出，订单系统不会收到任务。

    python main.py --config config.lan.yaml --check-qwen "请用左手拿蓝色薯片"

将当前使用的配置文件中的 llm_mode 设为 qwen。qwen.model 需要匹配 --served-model-name，qwen.url 默认指向 http://127.0.0.1:28642/v1/chat/completions。若使用自己的 OpenAI 兼容服务，填写实际接口和模型名，并确保服务支持 JSON 对象输出。disable_thinking 用于支持该参数的 Qwen 模板。若接口需要鉴权，设置 RETAIL_QWEN_API_KEY。直接点选商品由商品 ID 创建订单。

## 双臂订单和训练指令

顾客页面保留六张商品卡。点卡片或文字未指定手臂时，固定台架模式使用左臂，其他模式使用该商品在 products.json 中的 default_arm，初始值为 right。输入「用右臂拿一罐蓝色薯片」可指定右臂。要求双臂共同抓取或同时指定冲突手臂时，页面会提示重新选择。

Qwen 输出 product_id、quantity、arm 和可选的 clarification。执行侧用文字中的明确手臂约束复核 arm，按商品与手臂查固定指令。订单、管理员页和 JSONL 记录携带实际选用的手臂。

采集时，每种商品分别标注左臂和右臂抓取。直接复制 [products.json 中的十二条固定指令](products.json) 作为训练标签，保留英文大小写和标点。例如蓝色薯片对应以下两条。

    Pick up a blue can of potato chips with your left arm.
    Pick up a blue can of potato chips with your right arm.

## π0.5

在管理员页的「π0.5 推理模型」中刷新列表，选择检查点，点击「启动模型」或「切换模型」。默认扫描 /data/zk_ws/pi05_checkpoints 下的「策略配置/实验名/步数」目录，支持包含 selection.json 的 selected_checkpoints 子目录。只列出同时包含 params 与 assets 的数字步数目录。首选 pi05_bpx_cf_ours/bpx_quad_diff_fm_bs4_v004/49999。后续默认选中最近成功启动的模型，重启网页服务后仍需主动启动推理。

按已有环境核对 config.lan.yaml 的 openpi.project_dir（默认 ~/zzk_data/openpi-bpx-pi05-finetune）和 checkpoints_dir。Web 服务账号需要能找到 uv，必要时在 openpi.uv 填写绝对路径。管理员的操作在 OpenPI 工程目录执行，进程使用 GPU 2、3，显存比例 0.5。推理端口为 23789。预热完成并通过 /healthz 后显示就绪。若使用 config.local.yaml，请核对上述参数以及工控机的 vla.port。

有活动订单时禁止更换或停止模型，切换期间暂停接单。切换失败会尝试恢复原模型。在管理员页查看进程日志或服务器的 records/openpi.log。正常关闭 Web 进程时会关闭它启动的推理服务。外部控制台或命令行启动的服务仍由原启动处管理，切换前应先结束其他客户端的策略执行并从原启动处停止服务。工控机以 mock 模式运行时，下单仍使用模拟抓取。

OpenPI 通过同一个端口响应 HTTP `/healthz` 和 WebSocket 推理。正常探活在原始日志中可能显示 `connection rejected (200 OK)`。管理员页过滤这类探活日志并保留实际握手、错误及预热记录。管理员页显示「已就绪」表示服务端预热和探活已通过，工控机还需独立确认 WebSocket 和 ROS 传感器状态。

工控机使用 `check_bpx.py --order-inference` 时，顾客订单进入只读推理流程。管理员点「确认开始只读推理」后，工控机调用当前已加载的 π0.5。记录类型为 `real_inference`，包含检查点、订单指令、预测形状与耗时。订单完成表示本次推理通过。原 BPX 控制台可保持策略停用。

工控机改用 `bpx_execution.py --base-secured` 时，管理员页显示固定台架实机抓取。管理员可从模型列表启动兼容一代 BPX 的 π0.5 检查点，顾客可从六种商品中任选其一。管理员点击「启动策略控制」后，原 BPX 节点先让双臂回位，再将策略目标发送到订单指定的单臂。模型暂时缺少新动作时，页面显示保持状态，直到收到可执行的动作。点击「停止控制」可中止回位、抓取或等待，页面显示工控机是否已确认。若已抓稳，点击「确认抓稳并停止策略」记录为实机抓取成功。三路相机预览独立于订单状态刷新，工控机以每路最高 8 帧/秒上传最新画面。

工控机用 `start_bpx_retail.py --base-secured` 启动时默认进入分段调试，管理员页导航方式显示「手动移动 · 分段调试」。先确认接单，手动到货架并确认抓取。抓取稳定后 BPX 截断推理并保持持物，现场核对商品后手动返回前台。前台到位确认后，使用同一检查点和手臂执行放置指令。手动确认物品已放稳后才完成订单。记录分别保存抓取与放置的指令、动作数、抓取判定方式和管理员确认。单独验证抓取时在工控机启动命令加 `--bench-pick`。

左右臂共用放置指令 `Place the object you are holding on the table.`。两臂的放置示教都用这条标签。

首次联调可以先用已有 BPX OpenPI 环境在服务器完成单次离线前向检查。传入完整的 checkpoint 步数目录，如 `…/pi05_bpx_cf_ours/<实验名>/49999`。脚本默认使用 ~/zzk_data/openpi-bpx-pi05-finetune/.venv/bin/python，项目在别处时可用 --openpi-root 指定。它从目录推断策略配置，以合成的三路图像、关节状态和固定蓝色薯片左臂指令检查 30×23 维有限输出，打印结果后退出。实际抓取能力要用现场观测另行验证。

    python scripts/check_pi05.py /path/to/checkpoint/step

使用服务器已有的 OpenPI 环境和已验证的策略启动方式。π0.5 服务在独立进程中常驻，模型权重留在服务器上。使用标准 OpenPI 启动脚本时，在 OpenPI 项目目录运行，替换实际策略配置名和 checkpoint 路径。

    CUDA_VISIBLE_DEVICES=2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
      uv run scripts/serve_policy.py --port=23789 policy:checkpoint \
      --policy.config=pi05_bpx_cf_ours \
      --policy.dir=/data/zk_ws/pi05_checkpoints/pi05_bpx_cf_ours/bpx_quad_diff_fm_bs4_v004/49999

工控机的 vla.host 和 vla.port 指向该推理进程。工控机项目的 README 说明输入字段、相机和控制器接口。

## 实验室局域网部署

config.lan.yaml 将 Web 服务绑定到服务器 192.168.50.227:28641。实验室的 robot_auth: ip 模式只允许来源地址为 192.168.50.120 的工控机同步任务，无需配置令牌。管理员登录口令由服务器单独生成。从项目目录运行。

    python main.py --config config.lan.yaml

手机连接实验室 Wi-Fi 后打开 http://192.168.50.227:28641/。管理员入口为 http://192.168.50.227:28641/admin。防火墙如限制入站，请在服务器上允许实验室网段访问 TCP 28641。

- 在 products.json 填写实测货架 station_id，取值 shelf_1、shelf_2、shelf_3。保留 null 的商品无法创建实机订单。模拟使用 config.yaml 的 mock_stations。
- 部署时可把商品配置复制为 products.local.json，在 config.local.yaml 设置 products_file: products.local.json。这样可以独立维护实测货架和默认手臂并更新程序，程序仍会校验十二条训练指令。
- 把商品照片放在 web/images/，将对应商品的 image 填为文件名。留空时网页显示对应商品的包装示意图。
- 使用旧版 config.local.yaml 时，在两侧添加顶层字段 robot_auth: ip，服务器保留 robot_allowed_ip。可选的 token 模式沿用两侧的 RETAIL_ROBOT_TOKEN。开发配置中的默认令牌仅限本机模拟。
- 管理页面使用 HTTP Basic。可通过 RETAIL_ADMIN_PASSWORD 或 config.yaml 配置口令。HTTP 下凭据通过局域网传输，应在实验室可信网段使用，跨网段访问可由 HTTPS 反向代理处理。
- 可通过 python main.py --config config.local.yaml 启动本地配置副本。服务以单进程运行，运行态订单保存在内存中。

## 控制、日志和故障恢复

默认约 1 秒未收到心跳时禁止新订单，页面提示重连。持续中断超过 15 秒显示离线。工控机重新报告空闲时，超过 robot_timeout_seconds 仍未接单的请求会被标为超时，避免网络恢复后突然执行旧订单。已接单的任务由原工控机报告结果。终态确认丢失时允许重发，服务端按任务去重。

管理员的确认操作与订单 ID、当前确认窗口和站点绑定。暂停会停止任务推进并保持，现场检查后可取消本单。控制台提供运行阶段、推理请求耗时、最近事件和已接入的相机画面。

从原先每件商品一条指令的版本切换时，在订单结束后同时更新并重启两个进程。协议不同的工控机无法接到订单。

records/orders.jsonl 每个终态订单写入一行，包括原始输入、实际发出的 VLA 指令、导航模式、模拟或实机标识、抓取起止时间、推理轮次耗时、总耗时、人工操作和结果。推理耗时为工控机观测到的单次请求耗时，包含传输和等待。中止中的推理以客户端实际等待时间记录。

工控机掉线时，服务器保留其活动订单归属，避免给另一实例重复派单。原工控机继续运行并恢复通信后会上报故障结果。如果原工控机进程无法恢复，先由现场操作员确认驻停、机械臂保持及商品状态，再重启两个应用。服务器重启会清除内存中的活动订单，已落盘记录仍保留。
