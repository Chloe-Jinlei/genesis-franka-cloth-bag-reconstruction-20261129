"""Write user-facing delivery notes after the selected experiment has stopped."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--latest',required=True)
p.add_argument('--branch',required=True)
p.add_argument('--best-checkpoint',required=True)
p.add_argument('--complete',action='store_true')
p.add_argument('--limitation',default='')
args=p.parse_args()
latest=ROOT/args.latest
summary=json.loads((latest/'run_summary.json').read_text())
branch=ROOT/args.branch
manifest=json.loads((branch/'branch_sources.json').read_text())
verdict=json.loads((branch/'task_verdict.json').read_text()) if (branch/'task_verdict.json').exists() else None
if args.complete and not (verdict and verdict.get('full_task_verified')):
    raise RuntimeError('Completed delivery requires the independent final task verdict')
finished='已完成完整动作序列' if args.complete else '完整动作序列尚未完成'
completed=['接触夹住第一条提手','打开袋口','另一机械臂接触夹起玩具熊','将熊放入袋内并松爪','撤手后熊仍完整在袋内']
if args.complete:completed+=['接触夹住第二条提手并通过试提保持']
status=dict(status='completed_in_documented_simulation_model' if args.complete else 'partial_not_completed',
    full_task_verified=args.complete,simulation_stopped=True,
    input_scope='Only user-supplied four initial images and specified asset directory; no external historical memories or original simulation scripts.',
    backend='Local Genesis GPU with CUDA IPC deformable contact',
    completed_stages=completed,incomplete_stages=[] if args.complete else ['第二条提手的有效夹持'],
    latest_attempt=args.latest,latest_attempt_status='verified_complete_in_model' if args.complete else 'partial',
    controller_report_before_final_verification=summary,final_task_verdict=verdict,
    latest_checkpoint=args.latest+'/checkpoints/final_state',best_stable_checkpoint=args.best_checkpoint,
    best_valid_branch=args.branch,physical_parameters='Documented uncalibrated hypotheses, not recovered measurements.',
    limitation=args.limitation,all_attempts_retained=True,
    simulation_cutoff_utc='2026-11-29T21:36:38Z',requested_deadline_utc='2026-11-29T21:41:38Z',
    environment_file='environment_info.json',engine_source_archive='genesis_engine_source.tar.gz',
    venv_retained_locally=str(ROOT/'.venv'),archive_exclusions=['.venv (preserved locally)','__pycache__','*.pyc'],
    saved_at_utc=datetime.now(timezone.utc).isoformat())
for name in ['audit_digest.json','terminal_verification.json','final_task_verification.json']:
    path=latest/name
    if path.exists():status[name]=json.loads(path.read_text())
(ROOT/'result_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))

notes=f'''Genesis 双臂布袋装熊实验 — 本次交付
日期：2026-11-29

结论：{finished}。
已完成：{'；'.join(completed)}。
{args.limitation}

先看“有效阶段.mp4”。它由真实检查点续跑分支的原始画面组成，无插值生成物体运动。
完整数据在“全部实验与检查点.tar.gz”；解压后的项目目录名为 independent_bag_20261128。
有效分支：{args.branch}
推荐状态：{args.best_checkpoint}
最新试验：{args.latest}，仿真时间 {summary['simulation_seconds']:.4f} 秒。

“最后一次试验.mp4”只含最后一次运行，“有效阶段.mp4”含选定的完整过程。
四个视角的阶段截图、原始轨迹、接触与执行力、物理参数、所有成功及失败尝试、源代码、环境版本、原生恢复检查点均保留。
原目录的 Python 环境仍在本机；归档另存引擎源码和依赖清单，未重复压入约9.2GB的环境目录。

布袋和熊都是可变形体，靠重力、接触和摩擦运动，没有固定物体粒子或预设物体轨迹。
材料参数是独立建模假设。四张静态图片无法唯一确定真实材料属性，本实验不声称还原了原仿真的全部参数。
终段只做一次必要结果确认，并复用前段已有审计；采样碰撞检查不等于连续时间的数学证明。

详细物理范围见“实验记录.txt”；恢复方法见“续跑说明.txt”；文件完整性见“归档校验.json”。
'''
(ROOT/'交付说明.txt').write_text(notes)

record=f'''独立 Genesis 双臂布袋装熊实验记录
2026-11-29

结果：{finished}。
{'；'.join(completed)}。
{args.limitation}

输入范围
仅使用本次提供的四张初始图片、指定 GitHub assets 目录和任务描述；没有读取外部历史记忆或原仿真动作脚本。原图副本在inputs，资产清单和来源在provenance.json及相关清单。

物理建模
使用本地Genesis GPU及CUDA IPC求解可变形体接触。仿真积分步长0.0025秒。
布袋：两个缝合面板、敞口、两个提手；厚0.6毫米，密度500kg/m³、面密度0.3kg/m²，总质量约0.121kg；E=5MPa、泊松比0.3，弯曲刚度5e-5Nm，摩擦系数0.5。
玩具熊：可变形四面体体积模型；约159×213×67毫米、质量约63.8克；密度100kg/m³、E=30kPa、泊松比0.3，稳定Neo-Hookean模型、摩擦系数0.6。
机器人及桌面为刚体。机器人关节由有力限的控制器驱动，抓取依赖实际接触和摩擦；没有对象附着、粒子钉住或逐帧指定对象位置。
这些参数是可解释但未经实物标定的假设，不是从静态图片测出的原始真值。

选定分支
run16初始开袋 → run26居中夹熊 → run27扩大开口 → run28调整熊朝向 → run29绕行对准 → run30进入袋内（只用到放手前58.1525秒）→ run31平滑释放 → run33竖直撤手 → 最终第二带试验。
run30原释放段曾有单帧每指0.131毫米行程超限，已通过run31的79毫米平滑开口替换。run32因对话中断未形成完整末态，未纳入有效过程。其他失败尝试全部保留，不混入有效分支。
实际采用的源运行、帧区间、时间边界及哈希以{args.branch}/branch_sources.json为准。

验证与限制
成功入袋判断检查974个表面顶点及1888个三角面中心，合计2862点；并在放手、撤手和最终夹持后观察保持。
每个积分步记录熊体四面体最小有向体积比J，非正值会停止实验。每步数据保存在各运行与有效分支的all_step_teddy_minimum_J.npy。
关节范围、执行力、桌面关系、夹持保持及布/熊表面穿插使用保存的物理状态检查。具体数值、覆盖范围和限制在各运行audit_digest.json及其他audit文件。
前段既有审计直接复用，按用户要求没有重新反复验证。
有限元材料、接触离散、网格密度和检查采样都存在近似，不能替代实物材料测试，也不承诺与用户已有原仿真一一相同。

交付包含
选定过程视频、每次试验视频、四视角阶段图；轨迹、动作日志、材料与接触设置、源码快照、规划候选、所有原生恢复数据；本地环境依赖锁定及Genesis引擎源码。
完整状态与结果索引见result_status.json和results/run_index.json。
'''
(ROOT/'实验记录.txt').write_text(record)

resume=f'''Genesis 双臂布袋装熊实验 — 续跑说明
2026-11-29

当前结论：{finished}。
{args.limitation}
推荐检查点：{args.best_checkpoint}
最后试验检查点：{args.latest}/checkpoints/final_state
有效视频及轨迹：{args.branch}/

本机环境
项目原目录：{ROOT}
其中.venv已保留，launch.sh使用该环境和本地Genesis。
Python3.12.14，Genesis1.4.3，pyuipc0.0.30，PyTorch2.11.0+cu128，RTX5070 Laptop GPU。
Genesis位置：/home/chloe/Desktop/genesis-local/genesis-world；版本ffd119c30118ebb9745fc009349efb2112a8cb76。

如何恢复
检查点保存刚体/FEM状态、原生IPC工作区、接触/控制状态、仿真时间、随机数状态、控制阶段及动作进度。
已有实际GPU跨检查点续跑，恢复重复性记录见results/run14/checkpoints/02_open_bag_resume_check/resume_validation.json。
恢复须保留同版本物理引擎、材料、拓扑和时间步；恢复后不要调用scene.reset。
控制阶段恢复不会自动跳回Python中断行。应按实际状态选择阶段，查看controller_state.json里的stage和motion_progress，并指定剩余目标，不能盲目重复已完成的动作。

从已完成撤手状态重跑最后抓取的确切入口（仅在需要新试验时执行）：
./launch.sh --resume results/run33/checkpoints/final_state --resume-phase second --second-handle-plan results/run33/second_handle_executable_plan.json --second-handle-force 4 --stop-after full --record-every 16 --output results/new_second_handle_attempt --deadline-utc YYYY-MM-DDTHH:MM:SSZ
把截止时间替换为新获准的UTC时间，使用不存在的输出目录。该计划绑定run33真实袋形，不能用于其他已经变形的状态。

其他阶段入口
initial、open、teddy、insert、align、place、drop、withdraw、second。
drop从放手前状态执行平滑张指；withdraw需要已完成释放和明确的末端目标；second要求熊已全在袋内。
当前控制器默认截止时间已过时后会主动停止，继续试验必须显式提供新的--deadline-utc。
launch_detached.py可启动有明确截止时间的独立进程，让后续“继续”等消息不打断仿真；PID和完整参数保存在launcher.json，终段控制器会保存检查点。

迁移与归档
genesis_engine_source.tar.gz含引擎及内置资产；requirements.lock.txt、environment_info.json记录依赖。
.venv保留在原机但不放入归档。迁移需重建同版本环境，调整可编辑安装路径、assets路径和原生工作区路径；不保证跨pyuipc版本直接恢复。
所有成功/失败尝试和中断输出均保存。run32只有中断前部分数据，勿作为完整末态恢复；使用run31或run33有效检查点。
归档文件的SHA256和逐文件清单提供完整性依据；完整性通过不等于某个失败试验在物理上成功。
'''
(ROOT/'续跑说明.txt').write_text(resume)
print(json.dumps({'reports_written':True,'full_task_verified':args.complete,'latest':args.latest,'branch':args.branch},ensure_ascii=False))
