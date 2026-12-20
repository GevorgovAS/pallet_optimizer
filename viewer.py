"""Offline assembly report."""
from dataclasses import asdict
from html import escape
import json
from pathlib import Path


def summary(document, result, audit, history):
    extra = {b.instance_id for b in result.added}
    plans = [[dict(asdict(p), extra=p.instance_id in extra) for p in plan]
             for plan in result.pallets]
    data = json.dumps(dict(job=document, plans=plans), ensure_ascii=False).replace('<', r'\u003c')
    passes = []
    for i, step in enumerate(history):
        name = step.get('stage', 'Базовый обход' if not i else 'Добор')
        if step.get('accepted') is False:
            name += ' (отклонено)'
        if step.get('allowed') is not None:
            name += ' · ' + (', '.join(step['allowed']) or 'отключён')
        passes.append(f"<li>{escape(name)} · {step['before']} → {step['after']} паллет · +{step['added']} коробок</li>")
    template = Path(__file__).with_name('viewer.html').read_text()
    status = 'Проверка пройдена' if audit['valid'] else 'Ошибка проверки'
    notes = [w for w in audit['warnings'] if 'weight' in w]
    return (template.replace('@status', f"{status} · предупреждений {len(audit['warnings'])}")
            .replace('@notes', escape(' '.join(notes))).replace('@passes', ''.join(passes))
            .replace('@data', data))
