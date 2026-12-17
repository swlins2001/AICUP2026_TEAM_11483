"""SolarDefect v3 native-resolution contrast and group-held-out validation."""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import solar_v1 as common
import solar_v2 as baseline
from solar_v2_data import ART as V2, HERE, ROOT, crop_module, paths, radiometry
from solar_v3_features import describe
from solar_v3_geometry import refine


VERSION = 'v3.0.0'
ART = HERE / f'artifacts_{VERSION}'
CLASSES = ('EO', 'IR')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_training():
    index = read_json(V2/'index_v2.json')
    predicted = {p['key']: p for p in read_json(V2/'oof_pipeline_v2.json')}
    return index, predicted


def feature_frame(task):
    frame, p = task
    image = common.read_im(frame['image'])
    mod = frame['mod']
    xgt = describe(image, [s['points'] for s in frame['gt']], mod)
    xpred = describe(image, p['points'], mod)
    return xgt, xpred


def extract(index, predicted, mod, workers):
    path = ART / f'features_{mod}.npz'
    if path.exists():
        return
    frames = [f for f in index['frames'] if f['mod'] == mod]
    gt, pred = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, pair in enumerate(pool.map(feature_frame, ((f, predicted[f['key']]) for f in frames)), 1):
            a, b = pair
            gt.append(a)
            pred.append(b)
            if i % 100 == 0 or i == len(frames):
                common.log('Feature extraction', mod, i, '/', len(frames))
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f, gt=np.concatenate([a for a in gt if len(a)]),
                 pred=np.concatenate([a for a in pred if len(a)]),
                 gt_counts=[len(a) for a in gt], pred_counts=[len(a) for a in pred],
                 keys=[f['key'] for f in frames])
    os.replace(path.with_suffix('.tmp'), path)


def sample_weights(y, groups):
    counts = collections.Counter(zip(y, groups))
    group_mass = {label: sum(count**.5 for (c, _), count in counts.items() if c == label)
                  for label in (0, 1)}
    # Positive weights control how aggressively to learn rare hotspots.
    w = np.array([(.15 if c else .85) / (group_mass[c] * counts[c, g]**.5)
                  for c, g in zip(y, groups)])
    return w * len(w) / w.sum()


def fit_models(x, y, groups, workers):
    w = sample_weights(y, groups)
    scaler = StandardScaler().fit(np.arcsinh(x))
    lr = LogisticRegression(C=.045, max_iter=450, random_state=20261111)
    lr.fit(scaler.transform(np.arcsinh(x)), y, sample_weight=w)
    booster = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=25, learning_rate=.07, l2_regularization=3.,
        early_stopping=False, random_state=20261111)
    booster.fit(x, y, sample_weight=w)
    trees = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=4,
        max_features=.45, max_depth=14, n_jobs=workers, random_state=20261111)
    trees.fit(x, y, sample_weight=w)
    return scaler, lr, booster, trees


def score_models(models, x):
    if not len(x):
        return np.empty((0, 3), np.float32)
    scaler, lr, booster, trees = models
    return np.column_stack([lr.predict_proba(scaler.transform(np.arcsinh(x)))[:, 1],
                            booster.predict_proba(x)[:, 1], trees.predict_proba(x)[:, 1]])


def model_inputs(index, frames):
    rows = [r for f in frames for r in index['rows'][f['offset']:f['offset']+f['count']]]
    return (np.asarray([r['binary'] for r in rows]), np.asarray([r['fold'] for r in rows]),
            np.asarray([r['split_group'] for r in rows]), np.asarray([r['train_eligible'] for r in rows]))


def overlap_diagnostic(p, gt, mod):
    anomaly = baseline.ANOM[mod]
    gt_all = [common.as_polygon(s['points']) for s in gt]
    pred_all = [common.as_polygon(q) for q in p['points']]
    _, iou, _, _ = common.overlaps(pred_all, gt_all)
    best_i = iou.argmax(1) if len(gt_all) else np.zeros(len(pred_all), int)
    best_v = iou.max(1) if len(gt_all) else np.zeros(len(pred_all))
    any_gt = iou.max(0) if len(pred_all) else np.zeros(len(gt_all))
    gt_positive = np.array([s['label'] == anomaly for s in gt], dtype=bool)
    match = (best_v >= .5) & (gt_positive[best_i] if len(gt_all) else False)
    return match, int((any_gt[gt_positive] >= .5).sum()), int(gt_positive.sum())


def train(index, mod, workers):
    pack = np.load(ART/f'features_{mod}.npz')
    by_key = {f['key']: f for f in index['frames']}
    frames = [by_key[k] for k in pack['keys']]
    y, fold, group, eligible = model_inputs(index, frames)
    gt, xp = pack['gt'], pack['pred']
    frame_fold = np.asarray([f['fold'] for f in frames])
    pred_fold = np.repeat(frame_fold, pack['pred_counts'])
    oof = np.zeros((len(xp), 3), np.float64)
    models = []
    for k in sorted(set(fold)):
        t, v = (fold != k) & eligible, fold == k
        m = fit_models(gt[t], y[t], group[t], workers)
        s = score_models(m, gt[v])
        common.log(mod, 'GT crop held-out fold', k, 'AP',
                   [round(average_precision_score(y[v], a), 5) for a in s.T])
        sel = pred_fold == k
        oof[sel] = score_models(m, xp[sel])
        models.append(m)
    with (ART/f'models_{mod}.tmp').open('wb') as f:
        pickle.dump(models, f, protocol=5)
    os.replace(ART/f'models_{mod}.tmp', ART/f'models_{mod}.pkl')
    np.save(ART/f'oof_scores_{mod}.npy', oof)


def geometry_case(task):
    frame, points = task
    image = common.read_im(frame['image'])
    gt = [{'label': 'solar_panel', 'points': s['points']} for s in baseline.evaluated_gt(frame)]
    metrics = []
    for factor in (0, .035, .075):
        qs = refine(image, points, factor)
        pred = [{'label': 'solar_panel', 'points': q} for q in qs]
        metrics.append(common.tiou_stats(gt, pred))
    return metrics


def select_geometry(index, predicted, workers):
    path = ART/'geometry_v3.json'
    if path.exists():
        return read_json(path)
    report = {}
    for mod in CLASSES:
        groups = collections.defaultdict(list)
        for f in index['frames']:
            if f['mod'] == mod:
                groups[f['split_group']].append(f)
        rng = np.random.default_rng(20261111)
        frames = [f for fs in groups.values() for f in rng.choice(fs, min(len(fs), 24), replace=False)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            cases = list(pool.map(geometry_case, ((f, predicted[f['key']]['points']) for f in frames)))
        results = [common.aggregate(s)['solar_panel'] for s in zip(*cases)]
        scores = {str(t): s for t, s in zip((0, .035, .075), results)}
        best = max(scores, key=lambda k: scores[k]['F1'])
        report[mod] = {'sample_frames': len(frames), 'scores': scores, 'factor': float(best)}
        common.log(mod, 'native boundary refinement', report[mod])
    common.save_json(path, report)
    return report


MIXES = {'lr': [1, 0, 0, 0], 'boost': [0, 1, 0, 0], 'trees': [0, 0, 1, 0],
         'mix': [.45, .35, .20, 0], 'linear_trees': [.65, 0, .35, 0],
         'cnn': [0, 0, 0, 1], 'native_cnn': [.35, .15, .15, .35]}


def baseline_scores(p, mod):
    context = np.asarray(p['context_probability'])
    if mod == 'IR':
        return context
    return .75 * context + .25 * np.asarray(p['probability'])


def refined_points(frame, p, factor):
    return refine(common.read_im(frame['image']), p['points'], factor) if factor else p['points']


def validation_frame(task):
    frame, p, factor = task
    gt = baseline.evaluated_gt(frame)
    mod = frame['mod']
    old, root = baseline.metric_cache(p, gt, mod)
    _, detected, total = overlap_diagnostic(p, gt, mod)
    if not factor:
        return old, root, old, root, detected, total
    new = {**p, 'points': refined_points(frame, p, factor)}
    cache, causes = baseline.metric_cache(new, gt, mod)
    return cache, causes, old, root, detected, total


def combined_scores(v2, v3, mix, weight):
    if weight == 0:
        return v2
    return (1-weight) * v2 + weight * (v3 @ MIXES[mix])


def label_scores(score, threshold, gate):
    positive = score >= threshold
    if gate and score.max(initial=0.) < gate:
        positive[:] = False
    return positive


def evaluate_choices(index, predicted, mod, factor, workers):
    pack = np.load(ART/f'features_{mod}.npz')
    by_key = {f['key']: f for f in index['frames']}
    frames = [by_key[k] for k in pack['keys']]
    ps = [predicted[f['key']] for f in frames]
    by_group = collections.defaultdict(list)
    for i, f in enumerate(frames):
        by_group[f['split_group']].append(i)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(validation_frame, zip(frames, ps, [factor]*len(ps))))
    cs, roots, olds, old_roots, detected, total = zip(*rows)
    base = [baseline_scores(p, mod) for p in ps]
    base_threshold = .2 if mod == 'IR' else .4
    oof = np.load(ART/f'oof_scores_{mod}.npy')
    cnn = np.concatenate([p['probability'] for p in ps])
    new = np.split(np.column_stack([oof, cnn]), np.cumsum(pack['pred_counts'])[:-1])
    anomaly = baseline.ANOM[mod]
    known_causes = set().union(*(set(r[1]) for r in roots))
    variants = []

    def evaluate(mix, weight, threshold, caches, root, rim, gate=0.):
        positive = [label_scores(combined_scores(a, b, mix, weight), threshold, gate) for a, b in zip(base, new)]
        stats = [baseline.cached_stats(c, pos, mod) for c, pos in zip(caches, positive)]
        result = common.aggregate(stats)
        groups = {g: common.aggregate([stats[i] for i in ids])[anomaly] for g, ids in by_group.items()}
        group_f1 = np.mean([r['F1'] for r in groups.values() if r['GT'] >= 4])
        counts = collections.Counter()
        for r, pos, p in zip(root, positive, ps):
            matches, _ = baseline.match_causes(r, pos, p['cause'], mod)
            counts.update(matches)
        objective = .78*result[anomaly]['F1'] + .17*group_f1 + .05*result['solar_panel']['F1']
        return {'model': mix, 'weight': weight, 'threshold': threshold, 'rim': rim, 'gate': gate, 'metrics': result,
                'groups': groups, 'cause_matches': dict(counts), 'cause_coverage': len(counts)/len(known_causes),
                'objective': float(objective)}, stats

    old, baseline_stats = evaluate('lr', 0, base_threshold, olds, old_roots, 0)
    variants.append(old)
    if factor:
        variants.append(evaluate('lr', 0, base_threshold, cs, roots, factor)[0])
    options = [('lr', 0)] + [(m, w) for m in MIXES if not MIXES[m][-1] for w in (.5, 1.)]
    if mod == 'IR':
        options.extend([(m, w) for m in ('cnn', 'native_cnn') for w in (.2, .35, .5, 1.)])
    for mix, weight in options:
        for threshold in (.025, .04, .06, .08, .1, .13, .16, .20, .25, .30, .36, .42, .50, .58, .66, .74, .82):
            variants.append(evaluate(mix, weight, threshold, cs, roots, factor)[0])
    if mod == 'IR':
        for t in (.13, .16, .20):
            for gate in (.26, .34, .45):
                variants.append(evaluate('lr', 0, t, cs, roots, factor, gate)[0])
    valid = [r for r in variants if r['cause_coverage'] == 1] or variants
    best = max(valid, key=lambda row: row['objective'])
    selected, final_stats = evaluate(best['model'], best['weight'], best['threshold'],
                                    cs if best['rim'] else olds, roots if best['rim'] else old_roots,
                                    best['rim'], best['gate'])
    report = {'baseline': old, 'selected': selected,
              'oracle_geometry_recall_IoU50': sum(detected)/sum(total),
              'oracle_geometry_recall_by_group': {g: {'covered': sum(detected[i] for i in ids),
                   'gt': sum(total[i] for i in ids)} for g, ids in by_group.items()},
              'top_variants': sorted(valid, key=lambda row: row['objective'], reverse=True)[:12]}
    common.log(mod, 'OOF geometry recall @IoU50', report['oracle_geometry_recall_IoU50'],
               'baseline', old['metrics'], 'selected', selected['metrics'],
               {k: selected[k] for k in ('model', 'weight', 'threshold', 'rim', 'gate', 'cause_matches')})
    return report, baseline_stats, final_stats


def validate(index, predicted, workers):
    geometry = select_geometry(index, predicted, workers)
    report = {'version': VERSION, 'geometry': geometry}
    old, new = [], []
    for mod in CLASSES:
        report[mod], a, b = evaluate_choices(index, predicted, mod, geometry[mod]['factor'], workers)
        old.extend(a)
        new.extend(b)
    report['baseline'] = common.aggregate(old)
    report['selected'] = common.aggregate(new)
    report['method'] = ('Group-held-out classifier and detector. Geometry and operating points selected '
                        'on these same predictions. Text coverage uses derived training causes.')
    common.save_json(ART/'validation_v3.json', report)
    common.log('OOF v2 vs v3', report['baseline']['F1_TIoU'], report['selected']['F1_TIoU'])
    return report


def load_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)


def predict_case(task):
    key, rows, root, mod, native, need_crops, rim = task
    image = common.read_im(root/key)
    points = [row['points'] for row in rows]
    new = describe(image, points, mod) if native else None
    crops = []
    if need_crops and points:
        normalized = radiometry(image, mod)
        crops = [crop_module(normalized, p) for p in points]
    refined = refine(image, points, rim)
    return key, rows, refined, new, crops


def predict_mod(keys, original, root, mod, config, workers):
    import torch
    from solar_v2_net import load_classifier, device_available
    from solar_v2_thermal import context_path, describe as v2_describe, predict_thermal

    weight, threshold, rim, gate = (config[k] for k in ('weight', 'threshold', 'rim', 'gate'))
    old_threshold = .2 if mod == 'IR' else .4
    if weight == 0 and threshold == old_threshold and rim == 0 and gate == 0:
        return {k: original[k] for k in keys}, {'unchanged': True}
    components = MIXES[config['model']]
    native = weight > 0 and any(components[:3])
    new_cnn = weight > 0 and components[3] > 0
    models = load_pickle(ART/f'models_{mod}.pkl') if native else []
    needs_base = weight < 1 and (weight > 0 or threshold != old_threshold or gate > 0)
    needs_cnn = new_cnn or (needs_base and mod == 'EO')
    context = load_pickle(context_path(mod)) if needs_base else []
    device = device_available()
    nets = []
    result = {}
    gain, loss, base_disagreements = 0, 0, 0
    anomaly = baseline.ANOM[mod]
    all_scores = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(keys), 24):
            cases = list(pool.map(predict_case, ((k, original[k], root, mod, native, needs_base or needs_cnn, rim)
                                                 for k in keys[start:start+24])))
            case_counts = [len(case[1]) for case in cases]
            total = sum(case_counts)
            if needs_cnn and total:
                if not nets:
                    nets = [load_classifier(V2/'models'/f'clf_{mod}_fold{f}.pt', device) for f in range(3)]
                all_crops = [c for case in cases for c in case[4]]
                net_score, _ = baseline.classify_crops(all_crops, nets, device, batch=48)
            else:
                net_score = np.zeros(total)
            if weight and total:
                all_v3 = np.zeros((total, 4))
                all_v3[:, 3] = net_score
            if native and total:
                feature_batch = np.concatenate([case[3] for case in cases if len(case[1])])
                all_v3[:, :3] = np.mean([score_models(m, feature_batch) for m in models], axis=0)
            if weight and total:
                new_scores = np.split(all_v3, np.cumsum(case_counts)[:-1])
            else:
                new_scores = [None] * len(cases)
            if needs_base and total:
                old_features = list(pool.map(lambda case: v2_describe(case[4], [r['points'] for r in case[1]], mod), cases))
                x = np.concatenate([x for x in old_features if len(x)])
                old_scores = np.mean([predict_thermal(m, x) for m in context], axis=0)
                if mod == 'EO':
                    old_scores = .75*old_scores + .25*net_score
                old_scores = np.split(old_scores, np.cumsum(case_counts)[:-1])
            else:
                old_scores = [np.zeros(n) for n in case_counts]
            for (key, rows, geometry, _, crops), base_score, v3_score in zip(cases, old_scores, new_scores):
                old = np.array([r['label'] == anomaly for r in rows], dtype=bool)
                if not rows:
                    result[key] = []
                    continue
                if needs_base:
                    replay_diff = (base_score >= old_threshold) != old
                    base_disagreements += int(np.count_nonzero(replay_diff))
                    if np.any(replay_diff & (np.abs(base_score-old_threshold) > .003)):
                        raise RuntimeError(f'Unexpected v2 score replay drift on {key}')
                if weight or needs_base:
                    score = combined_scores(base_score, v3_score, config['model'], weight)
                    all_scores.extend(score.tolist())
                    selected = label_scores(score, threshold, gate)
                else:
                    selected = old
                new_indices = np.flatnonzero(selected & ~old)
                new_reasons = {}
                if len(new_indices):
                    if not nets:
                        nets = [load_classifier(V2/'models'/f'clf_{mod}_fold{f}.pt', device) for f in range(3)]
                    if crops:
                        new_crops = [crops[i] for i in new_indices]
                    else:
                        image = radiometry(common.read_im(root/key), mod)
                        new_crops = [crop_module(image, rows[i]['points']) for i in new_indices]
                    _, logits = baseline.classify_crops(new_crops, nets, device, batch=32)
                    indices = np.asarray(baseline.CAUSE_INDEX[mod])
                    new_reasons = {i: common.REASONS[baseline.CAUSES[c]] for i, c in
                                   zip(new_indices, indices[logits[:, indices].argmax(1)])}
                out = []
                for i, (row, point, yes) in enumerate(zip(rows, geometry, selected)):
                    item = {'label': anomaly if yes else 'solar_panel', 'points': point}
                    if yes:
                        item['reason'] = row['reason'] if old[i] else new_reasons[i]
                    out.append(item)
                result[key] = out
                gain += len(new_indices)
                loss += int(np.count_nonzero(old & ~selected))
            if start % 96 == 0 or start + len(cases) == len(keys):
                common.log('Test inference', mod, start+len(cases), '/', len(keys), 'promoted', gain, 'demoted', loss)
    del nets
    if device == 'cuda':
        torch.cuda.empty_cache()
    audit = {'promoted': gain, 'demoted': loss, 'v2_binary_replay_disagreements': base_disagreements}
    if all_scores:
        audit['score_quantiles'] = np.quantile(all_scores, [.5, .90, .95, .99, .999]).tolist()
    return result, audit


def predict(report, workers, baseline_file=None):
    _, test, kit, _, keys = paths()
    if baseline_file is None:
        v2_manifest = read_json(V2/'delivery_manifest_v2.json')
        baseline_file = Path(v2_manifest['submission'])
        if common.sha256(baseline_file) != v2_manifest['sha256']:
            raise ValueError('v2 submission does not match its manifest')
    original = read_json(baseline_file)
    if set(original) != set(keys):
        raise ValueError('v2 baseline key set differs from official test set')
    result, audit = {}, {}
    for mod in CLASSES:
        rows, audit[mod] = predict_mod([k for k in keys if k.split('/')[1] == mod], original,
                                       test.parent, mod, report[mod]['selected'], workers)
        result.update(rows)
    tags = []
    for mod in CLASSES:
        c = report[mod]['selected']
        tag = f'{c["model"]}w{c["weight"]:.2f}' if c['weight'] else 'v2'
        gate = f'g{c["gate"]:.3f}' if c['gate'] else ''
        tags.append(f'{mod}{tag}t{c["threshold"]:.3f}r{c["rim"]:.3f}{gate}')
    dest = ROOT/'產出'/'ChatGPT'/f'summit_{VERSION}_nativecontrast_3fold_{"_".join(tags)}_{common.stamp()}.json'
    common.save_json(dest, result)
    cmd = [sys.executable, str(kit/'make_submission.py'), '--check', str(dest),
           '--test-images', str(kit/'test_images.csv')]
    check = subprocess.run(cmd, capture_output=True, encoding='utf-8')
    log = check.stdout + '\n' + check.stderr
    (ART/'format_check_v3.txt').write_text(log, encoding='utf-8')
    common.log(log)
    check.check_returncode()
    manifest = {'version': VERSION, 'submission': str(dest), 'sha256': common.sha256(dest),
                'baseline_submission': str(baseline_file), 'baseline_sha256': common.sha256(baseline_file),
                'images': len(result), 'objects': dict(collections.Counter(r['label'] for p in result.values() for r in p)),
                'reason_counts': dict(collections.Counter(r['reason'] for p in result.values() for r in p if 'reason' in r)),
                'settings': {mod: {k: report[mod]['selected'][k] for k in ('model', 'weight', 'threshold', 'rim', 'gate')}
                             for mod in CLASSES}, 'audit': audit, 'heldout_v2': report['baseline'],
                'heldout_v3': report['selected'], 'model_sha256': {p.name: common.sha256(p) for p in ART.glob('models_*.pkl')},
                'official_format_checker_exit_code': check.returncode, 'public_score': None}
    common.save_json(dest.with_suffix('.manifest.json'), manifest)
    common.save_json(ART/'delivery_manifest_v3.json', manifest)
    common.log('FINAL SUBMISSION', dest, manifest['objects'])
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['extract', 'train', 'geometry', 'validate', 'predict', 'all'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--mod', choices=['EO', 'IR', 'both'], default='both')
    p.add_argument('--baseline', type=Path)
    args = p.parse_args()
    ART.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=args.workers):
        if args.mode == 'predict':
            predict(read_json(ART/'validation_v3.json'), args.workers, args.baseline)
            return
        index, predicted = load_training()
        if args.mode in ('extract', 'train', 'all'):
            for mod in (('IR', 'EO') if args.mod == 'both' else (args.mod,)):
                extract(index, predicted, mod, args.workers)
                if args.mode != 'extract' and not (ART/f'oof_scores_{mod}.npy').exists():
                    train(index, mod, args.workers)
        if args.mode == 'geometry':
            select_geometry(index, predicted, args.workers)
        if args.mode in ('validate', 'all'):
            report = validate(index, predicted, args.workers)
            if args.mode == 'all':
                predict(report, args.workers, args.baseline)


if __name__ == '__main__':
    main()
