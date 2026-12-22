"""Read-only access to the documented, run-local experiment exports."""

MATERIALS = {
    "initial_state.json": ("初始状态", "第 0 天的角色、状态和联系"),
    "events.jsonl": ("事件记录", "行动、结果与保存的事件详情"),
    "daily_metrics.csv": ("逐日指标", "已提交模拟日的汇总指标"),
    "summary.json": ("结果汇总", "实验的计数、指标、轨迹统计与分母"),
    "replay.json": ("回放数据", "逐日画面及角色行动"),
    "runner.json": ("运行配置与版本", "冻结的运行配置、版本和标识"),
    "intervention-protocol.json": ("干预协议", "该次运行保存的干预条件和规则"),
}


def material_path(run, filename):
    if filename not in MATERIALS:
        raise ValueError("unknown experiment material")
    path = run / filename
    if path.is_symlink() or not path.is_file():
        return None
    return path


def list_materials(run):
    return [{"file": filename, "label": label, "purpose": purpose,
             "available": material_path(run, filename) is not None}
            for filename, (label, purpose) in MATERIALS.items()]
