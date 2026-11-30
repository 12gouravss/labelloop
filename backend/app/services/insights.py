"""Project insights: how much the AI helped in *this* project, computed live from the app's own telemetry.

Same rules as the user-study analysis (eval/analyze_telemetry.py): active time per image is the sum of the gaps
between consecutive events, each gap capped (30 s), so breaks do not count; effort is compared per object.
"""
from collections import defaultdict
from typing import Any

ACTION_TYPES = {"click_pos", "click_neg", "polygon_vertex", "box_drawn"}
AI_SOURCES = {"sam2", "grabcut"}  # outline from the interactive model
AUTO_SOURCE = "auto"  # accepted auto-annotate proposal


def _effort(events: list[dict], idle_cap_s: float) -> dict[str, dict[str, float]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for e in events:
        if e.get("image_id") is not None:
            groups[(e["session_id"], e["image_id"], e["mode"])].append(e)
    tot: dict[str, dict[str, float]] = defaultdict(lambda: {"seconds": 0.0, "actions": 0, "objects": 0, "images": 0})
    for (_s, _i, mode), evs in groups.items():
        evs.sort(key=lambda e: e["client_ts"])
        objects = sum(e["type"] == "annotation_commit" for e in evs)
        if not objects:
            continue
        t = tot[mode]
        gaps = (min(b["client_ts"] - a["client_ts"], idle_cap_s * 1000) for a, b in zip(evs, evs[1:], strict=False))
        t["seconds"] += sum(gaps) / 1000
        t["actions"] += sum(e["type"] in ACTION_TYPES for e in evs)
        t["objects"] += objects
        t["images"] += 1
    out = {}
    for mode, t in tot.items():
        out[mode] = {"objects": int(t["objects"]), "images": int(t["images"]), "minutes": round(t["seconds"] / 60, 1),
                     "seconds_per_object": round(t["seconds"] / t["objects"], 1),
                     "actions_per_object": round(t["actions"] / t["objects"], 2)}
    return out


def _learning(events: list[dict], chunk: int = 10) -> dict[str, Any]:
    """Was the AI's top label suggestion the label the user kept? In order of labelling, per block of objects."""
    commits = sorted((e for e in events if e["type"] == "annotation_commit"
                      and (e.get("payload") or {}).get("suggested")), key=lambda e: e["client_ts"])
    right = [e["payload"]["suggested"] == e["payload"].get("class_name") for e in commits]
    blocks = []
    for i in range(0, len(right), chunk):
        part = right[i:i + chunk]
        blocks.append({"objects": f"{i + 1}–{i + len(part)}", "correct": round(sum(part) / len(part), 3)})
    auto = [e for e in commits if (e.get("payload") or {}).get("class_by") == "ai"]
    return {"n": len(right), "correct": round(sum(right) / len(right), 3) if right else None, "blocks": blocks,
            "set_by_ai": len(auto), "set_by_ai_correct": sum(e["payload"]["suggested"] == e["payload"]["class_name"]
                                                            for e in auto)}


def compute(events: list[dict], annotations: list[tuple[str, str]], images: list[str],
            idle_cap_s: float = 30.0) -> dict[str, Any]:
    """events: telemetry dicts; annotations: (label, source) of every saved object; images: status per image."""
    effort = _effort(events, idle_cap_s)
    saving = None
    if "manual" in effort and "assisted" in effort:
        m, a = effort["manual"], effort["assisted"]
        def less(key: str) -> float | None:
            return round(1 - a[key] / m[key], 3) if m[key] else None

        saving = {"time": less("seconds_per_object"), "actions": less("actions_per_object")}
    sources = {"ai_outline": 0, "auto_annotate": 0, "drawn_by_hand": 0}
    per_label: dict[str, int] = defaultdict(int)
    for label, source in annotations:
        per_label[label] += 1
        key = "auto_annotate" if source == AUTO_SOURCE else "ai_outline" if source in AI_SOURCES else "drawn_by_hand"
        sources[key] += 1
    count = defaultdict(int)
    missed_found = 0
    for e in events:
        count[e["type"]] += 1
        if e["type"] == "missed_shown":
            missed_found += int((e.get("payload") or {}).get("n", 0))
    return {
        "images": {"total": len(images), "done": sum(s == "done" for s in images)},
        "objects": {"total": len(annotations), "per_label": dict(sorted(per_label.items(), key=lambda kv: -kv[1]))},
        "outline_source": sources,
        "effort": effort,
        "saving": saving,
        "label_suggestion": _learning(events),
        "auto_annotate": {"runs": count["auto_annotate"], "accepted": count["proposal_accept"],
                          "rejected": count["proposal_reject"]},
        "missed_check": {"checks_with_flags": count["missed_shown"], "flags": missed_found,
                         "outlined_from_flag": count["missed_box_used"]},
    }
