/* ==========================================================================
   SPAR — Editorial Monograph Interaction Engine (v6)
   Zero external JS dependencies · Self-contained ES6+
   Real 30fps per-turn telemetry · 4 animated method plates · Full RoboDojo explorer
   ========================================================================== */

(() => {
  'use strict';

  /* Dynamic palette synced to active CSS variant (:root custom properties) */
  function readPalette() {
    const cs = getComputedStyle(document.documentElement);
    const g = (k, fb) => (cs.getPropertyValue(k) || '').trim() || fb;
    return {
      bg:         g('--bg', '#FFFFFF'),
      inset:      g('--inset', '#F7F7F7'),
      ink:        g('--ink', '#111111'),
      body:       g('--ink-body', '#333333'),
      muted:      g('--ink-muted', '#666666'),
      faint:      g('--ink-faint', '#8E8E8E'),
      rule:       g('--rule', '#E8E8E8'),
      ruleMid:    g('--rule-mid', '#CCCCCC'),
      accent:     g('--accent', '#111111'),
      accentSoft: g('--accent-soft', '#F2F2F2'),
      seriesMid:  g('--series-mid', '#5E5E5E'),
      stone:      g('--stone', '#D8D8D8'),
      stoneMid:   g('--stone-mid', '#737373'),
      track:      g('--track', '#F0F0F0'),
      brick:      g('--brick', '#A63A2B'),
      brickSoft:  g('--brick-soft', '#FBF4F3')
    };
  }
  let P = null;
  function getPal() {
    if (!P) P = readPalette();
    return P;
  }

  /* ========================================================================
     1. REAL-WORLD PHYSICAL ROBOT ROLLOUTS (5 14-DOF AGILEX PIPER DEMOS)
     Every turn action loaded live from media/telemetry/*.json
     ======================================================================== */
  const REAL_TASKS = {
    meituan: {
      id: 'meituan',
      totalTurns: 186,
      title: '7-Block MEITUAN Spelling',
      shortMeta: '186 turns · 15×',
      video: 'media/videos/meituan_spelling.mp4',
      poster: 'media/videos/meituan_spelling.jpg',
      telemetryUrl: 'media/telemetry/meituan_spelling.json',
      desc: 'Sustains coherent 186-turn closed-loop control across seven upright letter blocks (M→E→I→T→U→A→N), executing a dual-arm handoff, two-stage Rotate-Stage re-orientation on inverted block U, and five closed-jaw flush sweeps.',
      milestones: [
        { turnIdx: 48,  turn: 'T048', label: 'Arm Handoff',    frac: 0.25, event: 'Left Park → Right Takeover' },
        { turnIdx: 112, turn: 'T112', label: 'Rotate-Stage U', frac: 0.60, event: 'Two-Stage Re-Orientation' },
        { turnIdx: 157, turn: 'T157', label: 'Flush Sweep',    frac: 0.84, event: 'Closed-Jaw Alignment' },
        { turnIdx: 185, turn: 'T185', label: '7/7 Aligned',    frac: 0.99, event: 'Full Word Complete' }
      ]
    },

    rainbow: {
      id: 'rainbow',
      totalTurns: 122,
      title: 'Rainbow Block Sorting',
      shortMeta: '122 turns · 12×',
      video: 'media/videos/rainbow_sorting.mp4',
      poster: 'media/videos/rainbow_sorting.jpg',
      telemetryUrl: 'media/telemetry/rainbow_sorting.json',
      desc: 'Strictly orders five colored blocks (R→O→Y→G→B) across both arms; twice during active transport, SPAR spontaneously holds the left arm in mid-air Hover-Yield to clear a collision-free corridor for the right arm.',
      milestones: [
        { turnIdx: 8,   turn: 'T008', label: 'Dual Open',      frac: 0.08, event: 'Synchronized Jaw Prep' },
        { turnIdx: 49,  turn: 'T049', label: 'Hover-Yield #1', frac: 0.39, event: 'Emergent Collision Yield' },
        { turnIdx: 71,  turn: 'T071', label: 'Hover-Yield #2', frac: 0.57, event: 'Bimanual Yield + Grasp G' },
        { turnIdx: 102, turn: 'T102', label: 'Flush Sweep',    frac: 0.83, event: 'Closed-Jaw Alignment' }
      ]
    },

    sandwich: {
      id: 'sandwich',
      totalTurns: 97,
      title: 'Sandwich Assembly',
      shortMeta: '97 turns · 8×',
      video: 'media/videos/sandwich_assembly.mp4',
      poster: 'media/videos/sandwich_assembly.jpg',
      telemetryUrl: 'media/telemetry/sandwich_assembly.json',
      desc: 'Stacks deformable lettuce, ham slices, and top bread onto a plate; after an early lettuce grasp slips from the jaws, SPAR visually detects the empty gripper, re-opens to re-grasp, and finishes with 17 zero-delta self-stops.',
      milestones: [
        { turnIdx: 8,  turn: 'T008', label: 'Lettuce Slip',  frac: 0.11, event: 'Deformable Grasp Miss' },
        { turnIdx: 13, turn: 'T013', label: 'Self Re-Open',  frac: 0.17, event: 'Autonomous Slip Recovery' },
        { turnIdx: 42, turn: 'T042', label: 'Ham & Bread',   frac: 0.52, event: '1-Try Rack Transfer' },
        { turnIdx: 80, turn: 'T080', label: '17× Self-Stop', frac: 0.99, event: 'Zero-Delta Termination' }
      ]
    },

    time: {
      id: 'time',
      totalTurns: 137,
      title: 'Zero-Shot T→I→M→E Spelling',
      shortMeta: '137 turns · 0 TIME demos',
      video: 'media/videos/ood_time_spelling.mp4',
      poster: 'media/videos/ood_time_spelling.jpg',
      telemetryUrl: 'media/telemetry/ood_time_spelling.json',
      desc: 'Trained strictly on MEITUAN demonstrations with zero TIME trajectories; preserved foundation-model OCR overrides the training-order prior to bypass M, pick T first, pipeline I, and seat all four blocks in unseen order.',
      milestones: [
        { turnIdx: 15,  turn: 'T015', label: 'Skip M, Pick T', frac: 0.10, event: 'Overrides Training Prior' },
        { turnIdx: 41,  turn: 'T041', label: 'Pre-Fetch I',    frac: 0.27, event: 'Pipelined Bimanual Fetch' },
        { turnIdx: 95,  turn: 'T095', label: 'Pick M Third',   frac: 0.63, event: 'Re-Ordered Target #3' },
        { turnIdx: 136, turn: 'T136', label: 'Carry E → S4',   frac: 0.90, event: '4/4 Unseen Order Complete' }
      ]
    },

    recovery: {
      id: 'recovery',
      totalTurns: 36,
      title: 'Rim-Error Self-Correction',
      shortMeta: '36 turns · 4.5×',
      video: 'media/videos/self_correction.mp4',
      poster: 'media/videos/self_correction.jpg',
      telemetryUrl: 'media/telemetry/self_correction.json',
      desc: 'When an off-center release leaves block M perched on the raised tray rim (T14), SPAR spots the fault visually during retraction (T16, zL=5.8 cm), halts departure, re-grasps M (T18), and seats it flush inside the slot.',
      milestones: [
        { turnIdx: 14, turn: 'T014', label: 'Rim Release',   frac: 0.45, event: 'Block Perched on Rim' },
        { turnIdx: 16, turn: 'T016', label: 'Fault Seen',    frac: 0.50, event: 'Closed-Loop Visual Audit' },
        { turnIdx: 18, turn: 'T018', label: 'Self Re-Grasp', frac: 0.56, event: 'Autonomous Re-Grasp' },
        { turnIdx: 25, turn: 'T025', label: 'Seated Flush',  frac: 0.73, event: 'In-Slot Placement Complete' }
      ]
    }
  };

  /* ========================================================================
     2. BENCHMARK & VLM COLLAPSE AUDIT DATA (SEALED NUMBERS)
     ======================================================================== */
  const BENCH_VIEWS = {
    libero: {
      title: 'In-Domain Manipulation — LIBERO-2000',
      unit: '2,000 closed-loop episodes (4 suites × 500)',
      big: '99.55%',
      bigTone: 'normal',
      summary: 'Without a continuous action head or test-time scratchpad, <strong>SPAR-9B (0-CoT Fast)</strong> reaches 100.0% Spatial, 100.0% Object, 99.8% Goal, and 98.4% multi-stage Long &mdash; surpassing PEAR-27B (xhigh) by +25.2 pp overall and +45.2 pp on LIBERO-Long.',
      refLine: null,
      footnote: 'Hover or focus any row to inspect per-suite metrics below. All models evaluated under standard closed-loop LIBERO protocols.',
      rows: [
        { name: 'SPAR-9B RL (0-CoT Fast)', sub: 'Ours · 9B Native RUA', val: 99.55, fill: 'primary', kind: 'ours', detail: 'Spatial 100.0% · Object 100.0% · Goal 99.8% · Long 98.4% — 0 reasoning tokens, 92.0 ms P50 on LIBERO (2-cam 256×256, 1× RTX 5090D).' },
        { name: 'SPAR-9B RL (Think)', sub: 'Ours · 9B Compact CoT', val: 99.15, fill: 'secondary', kind: 'ours', detail: 'Spatial 99.4% · Object 100.0% · Goal 99.6% · Long 97.6% — compact ~22-token kinematic CoT.' },
        { name: 'Xiaomi-Robotics-0', sub: '4.7B Action-Head VLA', val: 98.10, fill: 'base', kind: 'other', detail: 'Spatial 98.4% · Object 99.6% · Goal 98.6% · Long 95.8% — collapses to 3.16% on 16-benchmark VLM audit.' },
        { name: 'StarVLA-OFT', sub: '4B Action-Head VLA', val: 98.00, fill: 'base', kind: 'other', detail: 'Spatial 99.0% · Object 99.8% · Goal 98.8% · Long 94.4% — continuous parallel MLP/L1 action-head VLA.' },
        { name: 'ABot-M0', sub: '4B+DiT Action-Head VLA', val: 97.70, fill: 'base', kind: 'other', detail: 'Spatial 98.6% · Object 99.6% · Goal 98.2% · Long 94.4% — drops to 4.89% VLM and 49.73% OOD Pro.' },
        { name: 'π0.5', sub: '3B Flow-Head VLA', val: 96.90, fill: 'base', kind: 'other', detail: 'Spatial 98.8% · Object 98.2% · Goal 98.0% · Long 92.4% — drops to 53.30% on LIBERO-Pro (0.75% task shift).' },
        { name: 'SPAR-9B Co-SFT (Think)', sub: 'Ours · Pre-RL Stage 2', val: 94.05, fill: 'secondary', kind: 'ours', detail: 'Spatial 97.4% · Object 98.4% · Goal 92.2% · Long 88.2% — pre-RL Stage 2 foundation from 278K Co-SFT.' },
        { name: 'GPT-6 Astra Max', sub: 'Closed Native RUA', val: 80.60, fill: 'base', kind: 'other', detail: 'Closed-weights frontier native robot-use agent evaluated under official closed-loop protocol.' },
        { name: 'PEAR-27B (xhigh)', sub: '27B RL-Only Native RUA', val: 74.40, fill: 'base', kind: 'other', detail: 'Spatial 85.8% · Object 97.0% · Goal 61.4% · Long 53.2% — requires verbose xhigh test-time thinking.' },
        { name: 'PEAR-27B (low)', sub: '27B Low-CoT Collapse', val: 21.90, fill: 'err', kind: 'bad', detail: 'Catastrophic −52.5 pp collapse when reasoning effort is throttled, exposing lack of weight-level 3D geometry.' }
      ]
    },

    ood: {
      title: 'Zero-Shot OOD Perturbations — LIBERO-Pro (4-OOD)',
      unit: 'Macro-avg across language, object, swap & task shifts (1,510 perturbed eps)',
      big: '80.25%',
      bigTone: 'normal',
      summary: '<strong>SPAR-9B (0-CoT Fast)</strong> leads &pi;<sub>0.5</sub> by <strong>+27.0 pp</strong> and PEAR-27B by <strong>+18.2 pp</strong> under zero-shot OOD perturbations, while action-head VLAs fall to 49.7&ndash;53.3% due to scene memorization.',
      refLine: null,
      footnote: 'Additional 7-perturbation LIBERO-Plus audit (1,400 perturbed trials): SPAR-9B RL reaches 89.71% (Think) and 89.64% (0-CoT Fast), up from 81.21% Co-SFT.',
      rows: [
        { name: 'SPAR-9B RL (0-CoT Fast)', sub: 'Ours · 9B · 89.64% Plus', val: 80.25, fill: 'primary', kind: 'ours', detail: '80.25% LIBERO-Pro 4-OOD macro-avg (+26.95 pp vs. π0.5, +18.15 pp vs. PEAR-27B); 89.64% on LIBERO-Plus.' },
        { name: 'SPAR-9B RL (Think)', sub: 'Ours · 9B · 89.71% Plus', val: 78.11, fill: 'secondary', kind: 'ours', detail: '78.11% LIBERO-Pro 4-OOD macro-avg and #1 89.71% on 7-perturbation LIBERO-Plus (1,400 trials).' },
        { name: 'SPAR-9B Co-SFT (Think)', sub: 'Ours · Pre-RL · 81.21% Plus', val: 73.95, fill: 'secondary', kind: 'ours', detail: 'Already outperforms every VLA and PEAR-27B on zero-shot OOD shifts prior to online RL.' },
        { name: 'PEAR-27B (xhigh)', sub: '27B RL-Only Native RUA', val: 62.10, fill: 'base', kind: 'other', detail: 'Preserves language grounding better than VLAs, yet trails 3× smaller SPAR-9B by 18.15 pp.' },
        { name: 'π0.5', sub: '3B Flow-Head VLA', val: 53.30, fill: 'base', kind: 'other', detail: 'Drops from 96.90% in-domain to 53.30% OOD macro-avg (and 0.75% on task re-specification).' },
        { name: 'ABot-M0', sub: '4B+DiT Action-Head VLA', val: 49.73, fill: 'base', kind: 'other', detail: 'Loses 48 percentage points under zero-shot language, object, swap, and task perturbations.' },
        { name: 'Xiaomi-Robotics-0', sub: '4.7B Action-Head VLA', val: 49.67, fill: 'base', kind: 'other', detail: 'Drops from 98.10% in-domain to 49.67% on LIBERO-Pro as bolted heads overfit training views.' }
      ]
    },

    vlm: {
      title: '16-Benchmark General & Embodied VLM Audit',
      unit: '59,214 samples · General QA, Spatial Grounding & 2D Pointing',
      big: '+5.09 pp',
      bigTone: 'normal',
      summary: 'Bolted action-head VLAs collapse to <strong>2.99&ndash;4.89%</strong> and even MoT architectures fall to <strong>5.24%</strong> on 2D pointing. <strong>SPAR-9B</strong> gains +5.09 pp above Qwen3.5-9B Base (73.25% overall, 78.38% pointing) with zero forgetting.',
      refLine: { val: 68.16, label: 'Qwen3.5-9B Base (68.16%)' },
      footnote: 'Dashed vertical rule marks unmodified Qwen3.5-9B Base (68.16%). Brick bars highlight catastrophic multimodal collapse. See Section 06 below for the complete 4-group VLA audit & all 16 benchmarks.',
      rows: [
        { name: 'SPAR-9B RL (Think)', sub: 'Ours · +5.09 pp · 78.38% pt', val: 73.25, fill: 'primary', kind: 'ours', detail: '73.25% across 16 general + embodied benchmarks (59,214 samples), including 78.38% 2D spatial pointing (beats Base on 15/16, 0.0% JSON leakage).' },
        { name: 'SPAR-9B Co-SFT', sub: 'Ours · +4.93 pp vs. Base', val: 73.09, fill: 'secondary', kind: 'ours', detail: '8–16% VLM co-supervision during Stage 2 Co-SFT lifts general + embodied VLM capability +4.93 pp above Base.' },
        { name: 'SPAR-9B RL (0-CoT Fast)', sub: 'Ours · +4.84 pp vs. Base', val: 73.00, fill: 'secondary', kind: 'ours', detail: 'Zero-CoT Fast preserves foundation-model reasoning (+4.84 pp over Base) while running LIBERO 2-cam at 92.0 ms.' },
        { name: 'Qwen3.8-27B-PEAR', sub: '27B Native RUA (−0.85 pp)', val: 69.82, fill: 'base', kind: 'other', detail: 'Largely retains general VLM scores via native text interface (69.82%, −0.85 pp vs. Qwen3.8-27B Base at 70.67%), yet trails 3× smaller SPAR-9B on embodied spatial & pointing.' },
        { name: 'Qwen3.5-9B Base', sub: 'Unmodified Base VLM', val: 68.16, fill: 'base', kind: 'other', detail: 'Reference unmodified foundation model before Embodied CPT, Co-SFT, and FDPO online RL.' },
        { name: 'Xiaomi-Robotics-1 (MoT)', sub: '5B MoT · 100K+ hrs UMI', val: 31.97, fill: 'err', kind: 'bad', detail: '31.97% overall VLM score (−33.08 pp vs. Qwen3-VL-4B Base) and collapses to 5.24% on embodied 2D pixel pointing.' },
        { name: 'ABot-M0', sub: '4B+DiT Action-Head VLA', val: 4.89, fill: 'err', kind: 'bad', detail: 'Catastrophic VLM collapse to 4.89% (−60.16 pp vs. Qwen3-VL-4B Base) with 0.00% on general vision & 2D pointing.' },
        { name: 'HY-VLA-0.5 (MoT)', sub: 'HunYuan-MoT-2B VLA', val: 4.07, fill: 'err', kind: 'bad', detail: 'Catastrophic forgetting: 4.07% (−52.27 pp vs. HY-Embodied-0.5 Base) with 0.00% on general vision & 2D pointing.' },
        { name: 'Xiaomi-Robotics-0', sub: '4.7B Flow-DiT LIBERO VLA', val: 3.16, fill: 'err', kind: 'bad', detail: 'Stage-2 LIBERO fine-tuning destroys general multimodal intelligence (3.16%, −61.89 pp; 0.00% across all 14 visual benchmarks).' },
        { name: 'LingBot-VLA-v2-6B', sub: '60Kh Pretrain VLA', val: 2.99, fill: 'err', kind: 'bad', detail: 'Severe catastrophic VLM collapse to 2.99% (−62.06 pp vs. Qwen3-VL-4B Base) despite 60K hours of pre-training.' }
      ]
    }
  };

  /* ========================================================================
     3. FULL ROBODOJO PER-TASK RESULTS (ALL 28 ACTIVE TASKS OF 54 EVALUATED)
     Verified on strictly held-out unseen layouts (layout_set = 0)
     ======================================================================== */
  const DOJO_PERTASK = [
    { task: 'align_blocks',                      rl: 94.0, sft: 28.0, pear: 74.0 },
    { task: 'stack_bowls',                       rl: 92.0, sft: 56.0, pear:  0.0 },
    { task: 'general_pickup',                    rl: 90.0, sft: 54.0, pear: 68.0 },
    { task: 'put_bottles_into_dustbin',          rl: 74.0, sft: 26.0, pear:  2.0 },
    { task: 'stack_bowls_random',                rl: 68.0, sft: 28.0, pear:  4.0 },
    { task: 'stack_blocks',                      rl: 45.8, sft: 20.0, pear:  0.0 },
    { task: 'stack_blocks_by_language',          rl: 26.0, sft:  8.0, pear:  0.0 },
    { task: 'cover_blocks',                      rl: 20.0, sft: 20.0, pear:  0.0 },
    { task: 'classify_objects',                  rl: 20.0, sft:  8.0, pear:  0.0 },
    { task: 'stack_blocks_random',               rl: 20.0, sft:  4.0, pear:  0.0 },
    { task: 'build_tower',                       rl: 12.0, sft: 26.0, pear:  0.0 },
    { task: 'pour_liquid_into_cup_random',       rl: 12.0, sft:  8.0, pear:  0.0 },
    { task: 'pour_liquid_into_cup',              rl:  8.0, sft:  0.0, pear:  0.0 },
    { task: 'make_toast',                        rl:  6.7, sft:  0.0, pear:  0.0 },
    { task: 'make_kong',                         rl:  6.5, sft:  4.0, pear:  0.0 },
    { task: 'fill_pen_holder',                   rl:  4.0, sft:  8.0, pear:  0.0 },
    { task: 'pick_from_conveyor_by_image',       rl:  4.0, sft:  2.0, pear:  0.0 },
    { task: 'fold_clothes',                      rl:  4.0, sft:  0.0, pear:  0.0 },
    { task: 'hang_mugs_random',                  rl:  4.0, sft:  0.0, pear:  0.0 },
    { task: 'pack_objects_into_box_random',      rl:  4.0, sft:  0.0, pear:  0.0 },
    { task: 'sort_nesting_dolls_by_size_random', rl:  4.0, sft:  0.0, pear:  0.0 },
    { task: 'fill_egg_holder',                   rl:  2.3, sft:  0.0, pear:  0.0 },
    { task: 'solve_equation',                    rl:  2.0, sft:  0.0, pear: 12.5 },
    { task: 'pour_balls_into_vase',              rl:  2.0, sft:  0.0, pear:  0.0 },
    { task: 'sort_nesting_dolls_by_size',        rl:  0.0, sft:  4.0, pear:  0.0 },
    { task: 'swap_blocks',                       rl:  0.0, sft:  2.0, pear:  0.0 },
    { task: 'match_and_pick_from_conveyor',      rl:  0.0, sft:  0.0, pear: 12.0 },
    { task: 'play_Xylophone',                    rl:  0.0, sft:  0.0, pear:  2.0 }
  ];

  /* ========================================================================
     4. REAL FDPO CONTROLLED 7-TASK RL CURVES (MATCHES FIG. 7 & TABLE 5)
     ======================================================================== */
  const RL_CURVES = {
    steps: [0, 10, 15, 20, 25, 30, 35, 40],
    fdpo: {
      h:      [0.00, 2.80, 4.21, 5.45, 6.87, 8.38, 9.72, 11.00],
      o:      [51.83, 61.28, 70.43, 74.39, 80.12, 84.10, 84.71, 87.46],
      align:  [63.64, 69.09, 84.85, 87.27, 92.12, 89.70, 92.73, 94.55],
      pickup: [39.88, 53.37, 55.83, 61.35, 67.90, 78.40, 76.54, 80.25]
    },
    dapo: {
      steps:  [0, 10, 15, 20, 25, 30],
      h:      [0.00, 3.81, 5.70, 7.63, 9.64, 11.40],
      o:      [51.83, 63.41, 66.77, 72.87, 78.29, 81.04],
      align:  [63.64, 78.79, 81.21, 84.85, 88.48, 90.91],
      pickup: [39.88, 47.85, 52.15, 60.74, 67.90, 70.99]
    },
    neso: {
      steps:  [0, 10, 15, 20, 25, 30, 35, 40, 45, 50],
      h:      [0.00, 2.07, 3.03, 3.97, 5.02, 6.11, 7.06, 8.04, 9.02, 10.03],
      o:      [51.83, 58.23, 61.28, 68.90, 71.65, 75.84, 79.51, 79.51, 81.04, 79.51],
      align:  [63.64, 70.30, 78.79, 84.24, 84.85, 87.88, 88.48, 89.70, 93.33, 87.88],
      pickup: [39.88, 46.01, 43.56, 53.37, 58.28, 63.58, 70.37, 69.14, 68.52, 70.99]
    },
    noscah: {
      h: [0.00, 3.45, 6.37],
      o: [51.83, 58.72, 70.64]
    },
    hardBars: [
      { label: 'RoboDojo-2 Unseen', sub: '109 held-out layouts', s0: 55.05, neso: 78.90, dapo: 83.49, fdpo: 88.07 },
      { label: '7-Task Unseen',     sub: 'Matched Step 30',      s0: 15.70, neso: 27.42, dapo: 30.30, fdpo: 33.33 },
      { label: 'Stack Bowls',       sub: 'Multi-stage hard',     s0:  8.00, neso: 36.00, dapo: 33.33, fdpo: 48.00 },
      { label: 'Put Bottles',       sub: 'Bimanual handover',    s0:  4.00, neso: 30.00, dapo: 34.00, fdpo: 36.00 }
    ]
  };

  /* ========================================================================
     5. RTX 5090D EDGE ENGINE WATERFALL DATA (27B STRICTLY SCOPED TO #edge)
     ======================================================================== */
  const EDGE_SCALES = {
    '9b': {
      title: 'Cumulative Latency Waterfall — SPAR-9B (1× RTX 5090D)',
      sub: '3-Suite Sim Mean (ms) · batch=1 · 0-CoT · Open-Loop MAE = 0.000',
      maxMs: 1850,
      steps: [
        { name: 'Dual-GPU BF16 HTTP Baseline', hw: '2× RTX 5090D · No prefix cache', ms: 1822.9, speed: '1.00× (1.0×/GPU)', state: 'base' },
        { name: '+ Single-GPU & Hybrid GDN/KV Cache', hw: '1× 5090D · BF16 (17.6 GiB)', ms: 1537.6, speed: '1.19× (2.4×/GPU)', state: 'step' },
        { name: '+ Zero-Weight Suffix Speculation', hw: '1× 5090D · Online suffix tree (k=10)', ms: 328.8, speed: '5.54× (11.1×/GPU)', state: 'step' },
        { name: '+ State-Protected FP4/FP8 & ViT Graph', hw: '1× 5090D · Protected GDN + CUDA ViT', ms: 231.6, speed: '7.87× (15.7×/GPU)', state: 'step' },
        { name: '+ Persistent 32-Layer Megakernel (Ours)', hw: '1× 5090D · Mixed FP4/FP8 (7.8 GiB)', ms: 148.7, speed: '12.26× (24.5×/GPU)', state: 'final' }
      ],
      highlights: [
        { val: '92.0 ms', key: 'LIBERO 2-cam 256×256 (>10 Hz) · 1× 5090D' },
        { val: '267.9–292.9 ms', key: 'Real 3× 640×480 AgileX Piper (8.3–8.7× · ≤0.52 mm)' },
        { val: '7.8 GiB', key: 'VRAM · 175–176 ms 3-cam Dojo/Twin2 (0.000 MAE)' }
      ]
    },
    '27b': {
      title: '27B Hybrid Backbone Acceleration Scaling (1–2× RTX 5090D)',
      sub: '64-Layer 27B Backbone · 3-Suite Sim Mean (ms) · 100% 0-CoT JSON',
      maxMs: 2020,
      steps: [
        { name: '27B BF16 HTTP Baseline', hw: '4× RTX 5090D · BF16 (51.0 GiB)', ms: 1990.7, speed: '1.00× (1.0×/GPU)', state: 'base' },
        { name: '+ Dual-GPU Selective FP8', hw: '2× 5090D · Aligned cache + suffix (k=24)', ms: 761.6, speed: '2.61× (5.2×/GPU)', state: 'step' },
        { name: '+ Single-Card 64L Megakernel (Ours)', hw: '1× 5090D · 19.7 GiB · 2.7× GDN state comp.', ms: 551.8, speed: '3.61× (14.4×/GPU)', state: 'step' },
        { name: '+ Dual-GPU Mixed FP4/FP8 (Ours)', hw: '2× 5090D · 21.4 GiB · ViT Graph + suffix', ms: 444.2, speed: '4.48× (9.0×/GPU)', state: 'final' }
      ],
      highlights: [
        { val: '444.2 ms', key: '2× 5090D 3-Suite (345.7 ms LIBERO 2-cam)' },
        { val: '19.7 GiB', key: 'Full 27B on 1× 24 GB Card (551.8 ms)' },
        { val: '14.4×', key: 'Single-Card Per-GPU Speedup' }
      ]
    }
  };

  /* ========================================================================
     6. STICKY TOC SCROLL-SPY & TOP READING PROGRESS BAR
     ======================================================================== */
  function initScrollSpy() {
    const tocLinks = Array.from(document.querySelectorAll('.toc-nav a[data-toc]'));
    const progressBar = document.getElementById('read-progress');
    const topbarEl = document.querySelector('.topbar');
    const sectionIds = ['abstract', 'paradigm', 'method', 'benchmarks', 'robodojo', 'vlm-audit', 'edge', 'citation'];
    const sections = sectionIds
      .map(id => ({ id, el: document.getElementById(id) }))
      .filter(s => s.el);

    let activeId = 'abstract';

    function setActive(id) {
      if (!id || id === activeId) return;
      activeId = id;
      tocLinks.forEach(link => {
        const isAct = link.dataset.toc === id;
        link.classList.toggle('active', isAct);
        if (isAct && window.innerWidth <= 820) {
          link.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
        }
      });
    }

    function updateProgressAndEdge() {
      const docEl = document.documentElement;
      const scrollTop = window.scrollY || docEl.scrollTop || 0;
      const maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
      const pct = Math.max(0, Math.min(100, (scrollTop / maxScroll) * 100));
      if (progressBar) progressBar.style.width = `${pct.toFixed(2)}%`;
      if (topbarEl) topbarEl.classList.toggle('is-scrolled', scrollTop > 110);

      if (scrollTop >= maxScroll - 24) {
        setActive('citation');
        return;
      }

      const marker = scrollTop + 140;
      let chosen = 'abstract';
      for (const s of sections) {
        if (s.el.offsetTop <= marker) chosen = s.id;
      }
      setActive(chosen);
    }

    tocLinks.forEach(link => {
      link.addEventListener('click', () => {
        if (link.dataset.toc) setActive(link.dataset.toc);
      });
    });

    window.addEventListener('scroll', updateProgressAndEdge, { passive: true });
    window.addEventListener('resize', updateProgressAndEdge, { passive: true });
    updateProgressAndEdge();
  }

  /* ========================================================================
     7. ZONE 1 — REAL-WORLD VIDEO STAGE + 30FPS REAL PER-TURN TELEMETRY
     ======================================================================== */
  function formatSigned(val, digits = 1) {
    const num = Number(val);
    const eps = digits === 1 ? 0.05 : 0.005;
    if (!Number.isFinite(num) || Math.abs(num) < eps) {
      return digits === 1 ? ' 0.0' : ' 0.00';
    }
    return (num > 0 ? '+' : '') + num.toFixed(digits);
  }

  function formatJsonNum(val, digits = 1) {
    const num = Number(val);
    const eps = digits === 1 ? 0.05 : 0.005;
    if (!Number.isFinite(num) || Math.abs(num) < eps) return '0.0';
    return num.toFixed(digits);
  }

  function setSparkBar(el, val, maxRange) {
    if (!el) return;
    const clamped = Math.max(-1, Math.min(1, (Number(val) || 0) / maxRange));
    const pct = Math.abs(clamped) * 50;
    if (clamped >= 0) {
      el.style.left = '50%';
      el.style.width = `${pct.toFixed(1)}%`;
    } else {
      el.style.left = `${(50 - pct).toFixed(1)}%`;
      el.style.width = `${pct.toFixed(1)}%`;
    }
  }

  function binarySearchTurn(turns, sec) {
    if (!turns || !turns.length) return null;
    let lo = 0;
    let hi = turns.length - 1;
    if (sec <= turns[0].s) return turns[0];
    if (sec >= turns[hi].s) return turns[hi];
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (turns[mid].s <= sec) lo = mid;
      else hi = mid - 1;
    }
    return turns[lo];
  }

  function buildCanonicalJsonHtml(turnObj, taskTitle) {
    const l = turnObj.l;
    const r = turnObj.r;
    const evNote = turnObj.ev ? ` · ${turnObj.ev}` : '';
    const wNote = `wL=${turnObj.w[0].toFixed(1)}cm, wR=${turnObj.w[1].toFixed(1)}cm`;
    return (
`<span class="tok-role">[SPAR-9B · 0-CoT]</span> <span class="tok-think">&lt;think&gt;&lt;/think&gt;</span> <span class="tok-muted">// ${turnObj.p} (${wNote}${evNote})</span>
{
  <span class="tok-key">"left_arm"</span>:      {<span class="tok-key">"x"</span>: <span class="tok-num">${formatJsonNum(l[0], 1)}</span>, <span class="tok-key">"y"</span>: <span class="tok-num">${formatJsonNum(l[1], 1)}</span>, <span class="tok-key">"z"</span>: <span class="tok-num">${formatJsonNum(l[2], 1)}</span>, <span class="tok-key">"roll"</span>: <span class="tok-num">${formatJsonNum(l[3], 2)}</span>, <span class="tok-key">"pitch"</span>: <span class="tok-num">${formatJsonNum(l[4], 2)}</span>, <span class="tok-key">"yaw"</span>: <span class="tok-num">${formatJsonNum(l[5], 2)}</span>}, <span class="tok-key">"left_gripper"</span>:  {<span class="tok-key">"width"</span>: <span class="tok-num">${formatJsonNum(l[6], 1)}</span>},
  <span class="tok-key">"right_arm"</span>:     {<span class="tok-key">"x"</span>: <span class="tok-num">${formatJsonNum(r[0], 1)}</span>, <span class="tok-key">"y"</span>: <span class="tok-num">${formatJsonNum(r[1], 1)}</span>, <span class="tok-key">"z"</span>: <span class="tok-num">${formatJsonNum(r[2], 1)}</span>, <span class="tok-key">"roll"</span>: <span class="tok-num">${formatJsonNum(r[3], 2)}</span>, <span class="tok-key">"pitch"</span>: <span class="tok-num">${formatJsonNum(r[4], 2)}</span>, <span class="tok-key">"yaw"</span>: <span class="tok-num">${formatJsonNum(r[5], 2)}</span>}, <span class="tok-key">"right_gripper"</span>: {<span class="tok-key">"width"</span>: <span class="tok-num">${formatJsonNum(r[6], 1)}</span>}
}`
    );
  }

  function initDemoStage() {
    const frame = document.getElementById('stage-frame');
    const video = document.getElementById('stage-video');
    const hud = document.getElementById('stage-hud');
    const turnEl = document.getElementById('hud-turn');
    const phaseEl = document.getElementById('hud-phase');

    const hudEls = {
      lx: document.getElementById('hud-lx'),
      ly: document.getElementById('hud-ly'),
      lz: document.getElementById('hud-lz'),
      lg: document.getElementById('hud-lg'),
      rx: document.getElementById('hud-rx'),
      ry: document.getElementById('hud-ry'),
      rz: document.getElementById('hud-rz'),
      rg: document.getElementById('hud-rg'),
      blx: document.getElementById('hud-bar-lx'),
      bly: document.getElementById('hud-bar-ly'),
      blz: document.getElementById('hud-bar-lz'),
      blg: document.getElementById('hud-bar-lg'),
      brx: document.getElementById('hud-bar-rx'),
      bry: document.getElementById('hud-bar-ry'),
      brz: document.getElementById('hud-bar-rz'),
      brg: document.getElementById('hud-bar-rg'),
      wl: document.getElementById('hud-wl'),
      wr: document.getElementById('hud-wr'),
      note: document.getElementById('hud-note')
    };

    const titleEl = document.getElementById('stage-title');
    const metaEl = document.getElementById('stage-meta');
    const descEl = document.getElementById('stage-desc');
    const msHost = document.getElementById('stage-milestones');
    const traceTurnEl = document.getElementById('stage-trace-turn');
    const traceEventEl = document.getElementById('stage-trace-event');
    const traceCodeEl = document.getElementById('stage-trace-code');

    const playBtn = document.getElementById('stage-play-btn');
    const hudBtn = document.getElementById('stage-hud-btn');
    const speedBtns = Array.from(document.querySelectorAll('.speed-btn[data-speed]'));
    const playlistBtns = Array.from(document.querySelectorAll('.playlist-item[data-task]'));

    if (!video || !hud || !playlistBtns.length) return;

    const telemetryCache = {};
    let currentTaskId = 'meituan';
    let currentRate = 1.0;
    let lastRenderedKey = '';
    let activeMsIdx = -1;
    let pendingSeekSec = null;
    let rafId = null;

    function fetchTelemetry(taskId) {
      if (telemetryCache[taskId]) return Promise.resolve(telemetryCache[taskId]);
      const task = REAL_TASKS[taskId];
      if (!task) return Promise.resolve(null);
      return fetch(task.telemetryUrl)
        .then(r => (r.ok ? r.json() : null))
        .then(data => {
          if (data && Array.isArray(data.turns)) {
            telemetryCache[taskId] = data;
          }
          return telemetryCache[taskId] || null;
        })
        .catch(() => null);
    }

    function setAxisVal(el, v) {
      if (!el) return;
      el.textContent = formatSigned(v, 1);
      el.classList.toggle('is-nz', Math.abs(Number(v) || 0) >= 0.05);
    }

    function renderTurn(task, turnObj) {
      if (!turnObj) return;
      const key = `${task.id}:${turnObj.t}`;
      if (key === lastRenderedKey) return;
      lastRenderedKey = key;

      const tStr = `T${String(turnObj.t).padStart(3, '0')}/${task.totalTurns}`;
      if (turnEl) turnEl.textContent = tStr;
      if (phaseEl) phaseEl.textContent = turnObj.p;
      hud.classList.toggle('is-fault', Boolean(turnObj.f));

      const l = turnObj.l;
      const r = turnObj.r;
      setAxisVal(hudEls.lx, l[0]);
      setAxisVal(hudEls.ly, l[1]);
      setAxisVal(hudEls.lz, l[2]);
      setAxisVal(hudEls.lg, l[6]);
      setAxisVal(hudEls.rx, r[0]);
      setAxisVal(hudEls.ry, r[1]);
      setAxisVal(hudEls.rz, r[2]);
      setAxisVal(hudEls.rg, r[6]);

      setSparkBar(hudEls.blx, l[0], 8.0);
      setSparkBar(hudEls.bly, l[1], 8.0);
      setSparkBar(hudEls.blz, l[2], 8.0);
      setSparkBar(hudEls.blg, l[6], 8.0);
      setSparkBar(hudEls.brx, r[0], 8.0);
      setSparkBar(hudEls.bry, r[1], 8.0);
      setSparkBar(hudEls.brz, r[2], 8.0);
      setSparkBar(hudEls.brg, r[6], 8.0);

      if (hudEls.wl) hudEls.wl.textContent = Number(turnObj.w[0]).toFixed(1);
      if (hudEls.wr) hudEls.wr.textContent = Number(turnObj.w[1]).toFixed(1);
      if (hudEls.note) hudEls.note.textContent = turnObj.ev ? turnObj.ev : '3×640×480';

      if (traceTurnEl) traceTurnEl.textContent = tStr;
      if (traceEventEl) {
        traceEventEl.textContent = turnObj.ev
          ? `${turnObj.p} · ${turnObj.ev}`
          : `${turnObj.p} · t=${turnObj.s.toFixed(2)}s`;
      }
      if (traceCodeEl) traceCodeEl.innerHTML = buildCanonicalJsonHtml(turnObj, task.title);

      // Highlight nearest milestone button
      let bestMs = 0;
      for (let i = 0; i < task.milestones.length; i++) {
        if (turnObj.t >= task.milestones[i].turnIdx - 2) bestMs = i;
      }
      if (bestMs !== activeMsIdx && msHost) {
        activeMsIdx = bestMs;
        msHost.querySelectorAll('.ms-btn').forEach((btn, i) => {
          btn.classList.toggle('active', i === bestMs);
        });
      }
    }

    function syncToVideoTime() {
      const task = REAL_TASKS[currentTaskId];
      const data = telemetryCache[currentTaskId];
      if (!task || !data) return;
      const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
      const turnObj = binarySearchTurn(data.turns, cur);
      renderTurn(task, turnObj);
    }

    function startRafLoop() {
      if (rafId !== null) return;
      const tick = () => {
        if (video.paused || video.ended) {
          rafId = null;
          return;
        }
        syncToVideoTime();
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    }

    function stopRafLoop() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function updatePlayLabel() {
      if (!playBtn) return;
      playBtn.textContent = video.paused ? 'Play' : 'Pause';
    }

    function loadTask(taskId, shouldReloadVideo) {
      const task = REAL_TASKS[taskId];
      if (!task) return;

      currentTaskId = taskId;
      lastRenderedKey = '';
      activeMsIdx = -1;
      pendingSeekSec = null;

      playlistBtns.forEach(btn => {
        const isAct = btn.dataset.task === taskId;
        btn.classList.toggle('is-active', isAct);
        btn.setAttribute('aria-pressed', String(isAct));
      });

      if (titleEl) titleEl.textContent = task.title;
      if (metaEl) metaEl.textContent = task.shortMeta;
      if (descEl) descEl.textContent = task.desc;

      if (msHost) {
        msHost.innerHTML = task.milestones.map((ms, i) => `
          <button class="ms-btn${i === 0 ? ' active' : ''}" type="button" data-ms-idx="${i}">
            <span class="ms-turn">${ms.turn}</span>
            <span class="ms-label">${ms.label}</span>
          </button>
        `).join('');

        msHost.querySelectorAll('.ms-btn').forEach(btn => {
          btn.addEventListener('click', () => {
            const idx = Number(btn.dataset.msIdx);
            const ms = task.milestones[idx];
            if (!ms) return;
            const data = telemetryCache[currentTaskId];
            let targetSec = null;
            if (data && data.turns[ms.turnIdx]) {
              targetSec = data.turns[ms.turnIdx].s;
              renderTurn(task, data.turns[ms.turnIdx]);
            } else if (Number.isFinite(video.duration) && video.duration > 0) {
              targetSec = ms.frac * video.duration;
            }
            if (targetSec !== null && Number.isFinite(video.duration) && video.duration > 0) {
              video.currentTime = Math.max(0, Math.min(video.duration - 0.05, targetSec));
            } else if (targetSec !== null) {
              pendingSeekSec = targetSec;
            }
          });
        });
      }

      fetchTelemetry(taskId).then(data => {
        if (currentTaskId !== taskId || !data) return;
        syncToVideoTime();
      });

      if (shouldReloadVideo) {
        video.poster = task.poster;
        const srcEl = video.querySelector('source');
        if (srcEl) srcEl.src = task.video;
        video.src = task.video;
        video.load();
        video.playbackRate = currentRate;
        video.play().catch(() => {});
      }
      updatePlayLabel();
    }

    video.addEventListener('loadedmetadata', () => {
      video.playbackRate = currentRate;
      if (pendingSeekSec !== null && Number.isFinite(video.duration) && video.duration > 0) {
        video.currentTime = Math.max(0, Math.min(video.duration - 0.05, pendingSeekSec));
        pendingSeekSec = null;
      }
      syncToVideoTime();
    });
    video.addEventListener('timeupdate', syncToVideoTime);
    video.addEventListener('seeked', syncToVideoTime);
    video.addEventListener('play', () => { updatePlayLabel(); startRafLoop(); });
    video.addEventListener('pause', () => { updatePlayLabel(); stopRafLoop(); syncToVideoTime(); });

    playlistBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const nextId = btn.dataset.task;
        if (nextId && nextId !== currentTaskId) loadTask(nextId, true);
      });
    });

    speedBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        currentRate = parseFloat(btn.dataset.speed) || 1.0;
        speedBtns.forEach(b => b.classList.toggle('active', b === btn));
        video.playbackRate = currentRate;
      });
    });

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        if (video.paused) video.play().catch(() => {});
        else video.pause();
        updatePlayLabel();
      });
    }

    if (hudBtn && frame) {
      hudBtn.addEventListener('click', () => {
        const hidden = frame.classList.toggle('hud-hidden');
        hudBtn.classList.toggle('active', !hidden);
        hudBtn.setAttribute('aria-pressed', String(!hidden));
      });
    }

    loadTask('meituan', false);
    // Warm up remaining 4 real telemetry JSONs silently in background
    Object.keys(REAL_TASKS).forEach(k => { if (k !== 'meituan') fetchTelemetry(k); });
    video.play().then(startRafLoop).catch(() => {});
  }

  /* ========================================================================
     8. SECTION 02 — PARADIGM MATRIX FOCUS
     ======================================================================== */
  function initParadigmGrid() {
    const cols = Array.from(document.querySelectorAll('#paradigm-grid .p-col'));
    cols.forEach(col => {
      const activate = () => cols.forEach(c => c.classList.toggle('is-active', c === col));
      col.addEventListener('click', activate);
      col.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
    });
  }

  /* ========================================================================
     9. SECTION 03.1 — 4-STAGE PHYSICAL SETPOINT TOKENIZER
        Real 30 Hz Open-Source RoboCoin (Galaxea R1-Lite) + Real 4-Stage Output
     ======================================================================== */
  function initMethodTokenizer() {
    const video = document.getElementById('tok-video');
    const badge = document.getElementById('tok-vid-badge');
    const noteEl = document.getElementById('tok-stage-note');
    const svgHost = document.getElementById('tok-svg-host');
    const jsonOut = document.getElementById('tok-json-out');
    const stageBtns = Array.from(document.querySelectorAll('[data-tok-stage]'));
    const playBtn = document.getElementById('tok-play-btn');
    const autoBtn = document.getElementById('tok-auto-btn');
    if (!video || !svgHost || !stageBtns.length) return;

    const STAGE_NOTES = {
      1: '<strong>Stage 1 &middot; Dual-Branch SO(3) Unwrapping:</strong> On this real 30 Hz Galaxea R1-Lite episode, pitch approaches +&pi;/2 and triggers 4 raw roll &plusmn;2&pi; wrap spikes (10 RPY jumps, brick dashed); dual-branch unwrapping yields 0 discontinuities.',
      2: '<strong>Stage 2 &middot; Chord &amp; SLERP Macro-Step Segmentation:</strong> Greedily merges 539 raw 30 Hz frames into <strong>47 macro-steps (11.5&times;)</strong> while bounding intermediate poses within &le;0.8 cm chord &amp; &le;0.10 rad geodesic SLERP error.',
      3: '<strong>Stage 3 &middot; Hysteresis Schmitt-Trigger Gripper Backdating:</strong> Dual thresholds (<code>&theta;<sub>open</sub>=5.2</code>, <code>&theta;<sub>close</sub>=2.8 cm</code>) debounce brief blips and backdate all 4 open/close events by 267&ndash;300 ms to mechanical onset.',
      4: '<strong>Stage 4 &middot; Stationary-Run Compression &rarr; Native JSON:</strong> Drops stationary settling pauses (e.g., 14 idle frames before atomic grasp at <code>f62&rarr;76</code>) and emits compact executable relative JSON <code>&Delta;EEF</code> setpoints.'
    };

    let stage = 1;
    let autoStep = true;
    let traceData = null;
    let lastJsonKey = '';
    let autoTimer = null;

    function selectStage(nextStage) {
      stage = nextStage;
      stageBtns.forEach(b => {
        const act = Number(b.dataset.tokStage) === stage;
        b.classList.toggle('active', act);
        b.setAttribute('aria-selected', String(act));
      });
      if (noteEl) noteEl.innerHTML = STAGE_NOTES[stage];
      drawFrame();
    }

    function drawFrame() {
      if (!traceData || !traceData.points || !traceData.points.length || !traceData.raw_stream) return;
      const pal = getPal();
      const raw = traceData.raw_stream;
      const pts = traceData.points;
      const dur = traceData.duration || 12.0;
      const curT = Number.isFinite(video.currentTime) ? (video.currentTime % dur) : 0;

      // Locate active macro-setpoint & check if playhead sits inside an idle-skipped gap
      let curIdx = 0;
      for (let i = 0; i < pts.length; i++) {
        if (pts[i].sec <= curT + 0.04) curIdx = i;
      }
      const curPt = pts[curIdx];
      const skippedGap = (traceData.stage4 && traceData.stage4.idle_windows || []).find(
        w => w.kind === 'skipped_idle' && curT >= w.s0 && curT < w.s1
      );

      if (badge) {
        badge.textContent = skippedGap
          ? `ROBOCOIN R1-LITE · IDLE DROP (${skippedGap.frames}f) · ${curT.toFixed(1)}s`
          : `ROBOCOIN R1-LITE · T${String(curPt.t).padStart(2, '0')}/${pts.length} · ${curT.toFixed(1)}s`;
      }

      const W = 450, H = 166, padL = 38, padR = 12, topY = 22, botY = 139;
      const plotW = W - padL - padR;
      const plotH = botY - topY;
      const xOf = s => padL + (Math.max(0, Math.min(dur, s)) / dur) * plotW;
      const playX = xOf(curT);

      // Subsample step 2 for 539-pt SVG paths (270 vertices, visually lossless at 400px)
      const stride = 2;
      let title = '';
      let content = '';

      if (stage === 1) {
        title = 'STAGE 1 · SO(3) ROLL UNWRAPPING (REAL 30 Hz · 4 RAW ±2π SPIKES → 0)';
        const yRoll = r => topY + ((4.3 - r) / 8.0) * plotH;

        // Build real raw wrapped polyline (includes sharp real +-2pi jumps) and smooth unwrapped polyline
        const rawPts = [];
        const unwPts = [];
        for (let i = 0; i < raw.s.length; i += stride) {
          const x = xOf(raw.s[i]).toFixed(1);
          rawPts.push(`${x},${yRoll(raw.raw_r[i]).toFixed(1)}`);
          unwPts.push(`${x},${yRoll(raw.unw_r[i]).toFixed(1)}`);
        }
        // Highlight exact jump frames
        const jumps = (traceData.stage1 && traceData.stage1.raw_roll_jumps) || [];
        const jumpMarks = jumps.map(jf => {
          const jx = xOf(raw.s[jf]).toFixed(1);
          return `<line x1="${jx}" y1="${topY}" x2="${jx}" y2="${botY}" stroke="${pal.brick}" stroke-opacity="0.32" stroke-width="0.9" stroke-dasharray="2 2"/>`;
        }).join('');

        content = `
          <line x1="${padL}" y1="${yRoll(Math.PI).toFixed(1)}" x2="${W - padR}" y2="${yRoll(Math.PI).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <line x1="${padL}" y1="${yRoll(0).toFixed(1)}" x2="${W - padR}" y2="${yRoll(0).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <line x1="${padL}" y1="${yRoll(-Math.PI).toFixed(1)}" x2="${W - padR}" y2="${yRoll(-Math.PI).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <text x="${padL - 5}" y="${(yRoll(Math.PI) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.4" fill="${pal.muted}">+π</text>
          <text x="${padL - 5}" y="${(yRoll(0) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.4" fill="${pal.muted}">0</text>
          <text x="${padL - 5}" y="${(yRoll(-Math.PI) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.4" fill="${pal.muted}">−π</text>
          ${jumpMarks}
          <polyline points="${rawPts.join(' ')}" fill="none" stroke="${pal.brick}" stroke-width="1.15" stroke-dasharray="3.5 2.5"/>
          <polyline points="${unwPts.join(' ')}" fill="none" stroke="${pal.accent}" stroke-width="1.95"/>
          <text x="${W - padR - 2}" y="${(topY + 10).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" font-weight="500" fill="${pal.accent}">SO(3) unwrapped (0 jumps)</text>
          <text x="${xOf(3.2).toFixed(1)}" y="${(botY - 6).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.brick}">Raw 30 Hz ±2π wrap</text>
        `;
      } else if (stage === 2) {
        title = `STAGE 2 · CHORD (≤0.8 cm) & SLERP (≤0.10 rad) · ${raw.s.length}f → ${pts.length} STEPS (${traceData.compression_ratio}×)`;
        const yZ = z => botY - ((Math.max(18, Math.min(46, z)) - 18) / 28) * plotH;
        const rawZPts = [];
        for (let i = 0; i < raw.s.length; i += stride) {
          rawZPts.push(`${xOf(raw.s[i]).toFixed(1)},${yZ(raw.z[i]).toFixed(1)}`);
        }
        const macroZPts = pts.map(p => `${xOf(p.sec).toFixed(1)},${yZ(p.pos[2]).toFixed(1)}`).join(' ');
        const splits = pts.map((p, idx) => {
          const sx = xOf(p.sec);
          const sy = yZ(p.pos[2]);
          const passed = p.sec <= curT + 0.05;
          const isCur = idx === curIdx;
          return `
            <line x1="${sx.toFixed(1)}" y1="${topY}" x2="${sx.toFixed(1)}" y2="${botY}" stroke="${passed ? pal.accent : pal.rule}" stroke-opacity="${passed ? '0.35' : '0.8'}" stroke-width="0.7" stroke-dasharray="2 2"/>
            ${(idx % 2 === 0 || isCur || p.grip) ? `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${isCur ? '3.3' : '2.0'}" fill="${passed ? pal.accent : pal.bg}" stroke="${pal.accent}" stroke-width="0.9"/>` : ''}
          `;
        }).join('');

        content = `
          <line x1="${padL}" y1="${yZ(44).toFixed(1)}" x2="${W - padR}" y2="${yZ(44).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <line x1="${padL}" y1="${yZ(32).toFixed(1)}" x2="${W - padR}" y2="${yZ(32).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <text x="${padL - 5}" y="${(yZ(44) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">44cm</text>
          <text x="${padL - 5}" y="${(yZ(32) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">32cm</text>
          <text x="${padL - 5}" y="${(yZ(20) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">20cm</text>
          ${splits}
          <polyline points="${rawZPts.join(' ')}" fill="none" stroke="${pal.stoneMid}" stroke-width="1.15" stroke-opacity="0.7"/>
          <polyline points="${macroZPts}" fill="none" stroke="${pal.ink}" stroke-width="1.5"/>
          <text x="${W - padR - 2}" y="${(topY + 10).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" font-weight="500" fill="${pal.accent}">30 Hz z(t) → 47 chord/SLERP macro splits</text>
        `;
      } else if (stage === 3) {
        title = 'STAGE 3 · SCHMITT GRIPPER BACKDATING (4 REAL EVENTS · −267 TO −300 ms)';
        const yW = w => botY - (Math.max(0, Math.min(8.8, w)) / 8.8) * plotH;
        const wPts = [];
        const cmdPts = [];
        for (let i = 0; i < raw.s.length; i += stride) {
          const x = xOf(raw.s[i]).toFixed(1);
          wPts.push(`${x},${yW(raw.w[i]).toFixed(1)}`);
          cmdPts.push(`${x},${yW(raw.open[i] ? 7.8 : 0.2).toFixed(1)}`);
        }
        const evs = (traceData.stage3 && traceData.stage3.events) || [];
        const evSvg = evs.map((ev, i) => {
          const ox = xOf(ev.onset_sec);
          const rx = xOf(ev.raw_sec);
          const bw = Math.max(5, rx - ox);
          const isClose = ev.type === 'CLOSE';
          return `
            <rect x="${ox.toFixed(1)}" y="${topY}" width="${bw.toFixed(1)}" height="${plotH}" fill="${pal.accentSoft}" stroke="${pal.accent}" stroke-width="0.75"/>
            <circle cx="${ox.toFixed(1)}" cy="${yW(ev.w_onset).toFixed(1)}" r="3.1" fill="${pal.accent}"/>
            ${i === 1 ? `<text x="${(ox + 4).toFixed(1)}" y="${(topY + 11).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="7.1" font-weight="500" fill="${pal.accent}">−${ev.backdate_ms}ms (${ev.dg > 0 ? '+' : ''}${ev.dg}cm)</text>` : ''}
            ${i === 3 ? `<text x="${(ox + 4).toFixed(1)}" y="${(topY + 11).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="7.1" font-weight="500" fill="${pal.accent}">−${ev.backdate_ms}ms (${ev.dg}cm)</text>` : ''}
            ${isClose ? `<line x1="${ox.toFixed(1)}" y1="${topY}" x2="${ox.toFixed(1)}" y2="${botY}" stroke="${pal.accent}" stroke-width="1"/>` : ''}
          `;
        }).join('');

        content = `
          <line x1="${padL}" y1="${yW(5.2).toFixed(1)}" x2="${W - padR}" y2="${yW(5.2).toFixed(1)}" stroke="${pal.muted}" stroke-width="0.85" stroke-dasharray="3 3"/>
          <line x1="${padL}" y1="${yW(2.8).toFixed(1)}" x2="${W - padR}" y2="${yW(2.8).toFixed(1)}" stroke="${pal.brick}" stroke-width="0.85" stroke-dasharray="3 3"/>
          <text x="${padL - 5}" y="${(yW(8) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">8cm</text>
          <text x="${padL - 5}" y="${(yW(4) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">4cm</text>
          <text x="${padL - 5}" y="${(yW(0) + 2).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">0</text>
          <text x="${W - padR - 2}" y="${(yW(5.2) - 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.0" fill="${pal.muted}">θ_open 5.2cm</text>
          <text x="${W - padR - 2}" y="${(yW(2.8) - 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.0" fill="${pal.brick}">θ_close 2.8cm</text>
          ${evSvg}
          <polyline points="${cmdPts.join(' ')}" fill="none" stroke="${pal.accent}" stroke-width="1.15" stroke-dasharray="3 2" stroke-opacity="0.7"/>
          <polyline points="${wPts.join(' ')}" fill="none" stroke="${pal.ink}" stroke-width="1.65"/>
        `;
      } else {
        const idleWins = (traceData.stage4 && traceData.stage4.idle_windows) || [];
        const totalIdle = (traceData.stage4 && traceData.stage4.total_idle_frames) || 50;
        title = `STAGE 4 · STATIONARY COMPRESSION (${totalIdle} IDLE/DWELL FRAMES → ${pts.length} JSON TURNS)`;
        const yZ = z => botY - ((Math.max(18, Math.min(46, z)) - 18) / 28) * plotH;
        const activePts = pts.map(p => `${xOf(p.sec).toFixed(1)},${yZ(p.pos[2]).toFixed(1)}`).join(' ');
        const idleRects = idleWins.map((w, idx) => {
          const x0 = xOf(w.s0);
          const x1 = xOf(w.s1);
          const rw = Math.max(8, x1 - x0);
          return `
            <rect x="${x0.toFixed(1)}" y="${topY}" width="${rw.toFixed(1)}" height="${plotH}" fill="${pal.brickSoft}" stroke="${pal.brick}" stroke-width="0.9" stroke-dasharray="3 2"/>
            ${idx === 0 ? `<text x="${(x0 + rw / 2).toFixed(1)}" y="${(topY + 11).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" font-weight="500" fill="${pal.brick}">DROP</text>` : ''}
            ${idx === 2 ? `<text x="${(x0 + rw / 2).toFixed(1)}" y="${(topY + 11).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" font-weight="500" fill="${pal.brick}">IDLE</text>` : ''}
          `;
        }).join('');

        content = `
          <text x="${padL - 5}" y="${(yZ(44) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">44cm</text>
          <text x="${padL - 5}" y="${(yZ(20) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.muted}">20cm</text>
          ${idleRects}
          <polyline points="${activePts}" fill="none" stroke="${pal.accent}" stroke-width="1.85"/>
          ${pts.filter((_, i) => i % 2 === 0).map(p => `<circle cx="${xOf(p.sec).toFixed(1)}" cy="${yZ(p.pos[2]).toFixed(1)}" r="2.2" fill="${pal.accent}"/>`).join('')}
          <text x="${W - padR - 2}" y="${(botY - 6).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="500" fill="${pal.accent}">47 active macro-setpoints → native JSON</text>
        `;
      }

      svgHost.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%">
          <text x="${padL}" y="12" font-family="JetBrains Mono, monospace" font-size="7.4" fill="${pal.muted}">${title}</text>
          <line x1="${padL}" y1="${botY}" x2="${W - padR}" y2="${botY}" stroke="${pal.ink}" stroke-opacity="0.32"/>
          ${content}
          <line x1="${playX.toFixed(1)}" y1="${topY - 2}" x2="${playX.toFixed(1)}" y2="${botY + 2}" stroke="${pal.ink}" stroke-width="1.25"/>
          <circle cx="${playX.toFixed(1)}" cy="${topY - 2}" r="2.3" fill="${pal.ink}"/>
          <text x="${padL}" y="${H - 5}" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.muted}">0.0s</text>
          <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.muted}">6.0s (Open-source RoboCoin · R1-Lite · 30 Hz @ 1.5×)</text>
          <text x="${W - padR}" y="${H - 5}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.muted}">${dur.toFixed(1)}s</text>
        </svg>
      `;

      const jsonKey = `${stage}:${curIdx}:${skippedGap ? 1 : 0}`;
      if (jsonKey !== lastJsonKey && jsonOut) {
        lastJsonKey = jsonKey;
        const d = curPt.d;
        const fSpan = Math.max(1, curPt.f1 - curPt.f0);
        const tag = skippedGap
          ? `STATIONARY PAUSE SKIPPED (f${skippedGap.f0}→${skippedGap.f1}, ${skippedGap.frames} raw frames dropped)`
          : `TURN T${String(curPt.t).padStart(2, '0')}/${pts.length} (f${curPt.f0}→${curPt.f1}, ${fSpan}f→1) · ${curPt.grip ? 'SCHMITT GRIP' : 'MACRO STEP'} · wL=${curPt.w.toFixed(1)} cm`;
        jsonOut.innerHTML =
`<span class="tok-role">[RoboCoin R1-Lite → JSON]</span> <span class="tok-muted">// ${tag}</span>
{<span class="tok-key">"left_arm"</span>:{<span class="tok-key">"x"</span>:<span class="tok-num">${formatJsonNum(d[0],1)}</span>,<span class="tok-key">"y"</span>:<span class="tok-num">${formatJsonNum(d[1],1)}</span>,<span class="tok-key">"z"</span>:<span class="tok-num">${formatJsonNum(d[2],1)}</span>,<span class="tok-key">"roll"</span>:<span class="tok-num">${formatJsonNum(d[3],2)}</span>,<span class="tok-key">"pitch"</span>:<span class="tok-num">${formatJsonNum(d[4],2)}</span>,<span class="tok-key">"yaw"</span>:<span class="tok-num">${formatJsonNum(d[5],2)}</span>}, <span class="tok-key">"left_gripper"</span>:{<span class="tok-key">"width"</span>:<span class="tok-num">${formatJsonNum(d[6],1)}</span>}}`;
      }
    }

    function startAutoCycle() {
      if (autoTimer) clearInterval(autoTimer);
      autoTimer = setInterval(() => {
        if (!autoStep) return;
        selectStage((stage % 4) + 1);
      }, 4200);
    }

    stageBtns.forEach(b => {
      b.addEventListener('click', () => {
        autoStep = false;
        if (autoBtn) {
          autoBtn.classList.remove('active');
          autoBtn.setAttribute('aria-pressed', 'false');
        }
        selectStage(Number(b.dataset.tokStage));
      });
    });

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        if (video.paused) video.play().catch(() => {});
        else video.pause();
        playBtn.textContent = video.paused ? 'Play' : 'Pause';
      });
    }

    if (autoBtn) {
      autoBtn.addEventListener('click', () => {
        autoStep = !autoStep;
        autoBtn.classList.toggle('active', autoStep);
        autoBtn.setAttribute('aria-pressed', String(autoStep));
      });
    }

    let tokRaf = null;
    const loop = () => {
      drawFrame();
      if (!video.paused) tokRaf = requestAnimationFrame(loop);
      else tokRaf = null;
    };
    video.addEventListener('play', () => {
      if (playBtn) playBtn.textContent = 'Pause';
      if (!tokRaf) tokRaf = requestAnimationFrame(loop);
    });
    video.addEventListener('pause', () => {
      if (playBtn) playBtn.textContent = 'Play';
      if (tokRaf) { cancelAnimationFrame(tokRaf); tokRaf = null; }
      drawFrame();
    });
    video.addEventListener('timeupdate', drawFrame);

    fetch('media/telemetry/tokenizer_trace.json')
      .then(r => r.json())
      .then(d => {
        traceData = d;
        selectStage(1);
        startAutoCycle();
        video.play().then(() => { if (!tokRaf) tokRaf = requestAnimationFrame(loop); }).catch(() => drawFrame());
      })
      .catch(() => {});
  }

  /* ========================================================================
     10. SECTION 03.2 — STAGE 1 EMBODIED CPT (4 TASKS ANIMATED ON REAL FRAMES)
     ======================================================================== */
  function initMethodCPT() {
    const stageEl = document.getElementById('cpt-stage');
    const tabs = Array.from(document.querySelectorAll('[data-cpt-task]'));
    const playBtn = document.getElementById('cpt-play-btn');
    if (!stageEl || !tabs.length) return;

    const ORDER = ['t1', 't2', 't3', 't4'];
    let curTask = 't1';
    let subStep = 0;
    let playing = true;

    function render() {
      const pal = getPal();
      tabs.forEach(t => {
        const act = t.dataset.cptTask === curTask;
        t.classList.toggle('active', act);
        t.setAttribute('aria-selected', String(act));
      });

      if (curTask === 't1') {
        const turnIdx = subStep % 3;
        const pts = [[188, 176], [226, 158], [268, 175]];
        const visPts = pts.slice(0, turnIdx + 1);
        const turnJsons = [
          '{"left_arm":{"x":+4.1,"y":+1.9,"z":+3.2,"roll":0.11},"left_gripper":{"width":0.0}}',
          '{"left_arm":{"x":+5.2,"y":+2.4,"z":+4.0,"roll":0.18},"left_gripper":{"width":0.0}}',
          '{"left_arm":{"x":+6.5,"y":+3.0,"z":+5.7,"roll":0.25},"left_gripper":{"width":0.0}}'
        ];
        stageEl.innerHTML = `
          <div class="cpt-visual-frame">
            <div class="cpt-multicam">
              <div class="cpt-cam-wrap">
                <img src="media/method/cpt_t1_head.jpg" alt="YAM overhead camera frame">
                <span class="cpt-cam-tag">[head] Turn t+${turnIdx}</span>
                <svg class="cpt-overlay-svg" viewBox="0 0 465 360" preserveAspectRatio="none">
                  <polyline points="${visPts.map(p => p.join(',')).join(' ')}" fill="none" stroke="${pal.accent}" stroke-width="3.2" stroke-dasharray="6 4"/>
                  ${visPts.map((p, i) => `
                    <circle cx="${p[0]}" cy="${p[1]}" r="${i === turnIdx ? 8 : 5}" fill="${i === turnIdx ? pal.accent : pal.bg}" stroke="${pal.ink}" stroke-width="2"/>
                  `).join('')}
                </svg>
              </div>
              <div class="cpt-wrist-stack">
                <div class="cpt-cam-wrap">
                  <img src="media/method/cpt_t1_lwrist.jpg" alt="YAM left wrist camera frame">
                  <span class="cpt-cam-tag">[left_wrist]</span>
                </div>
                <div class="cpt-cam-wrap">
                  <img src="media/method/cpt_t1_rwrist.jpg" alt="YAM right wrist camera frame">
                  <span class="cpt-cam-tag">[right_wrist]</span>
                </div>
              </div>
            </div>
          </div>
          <div class="cpt-copy-col">
            <div class="cpt-task-kicker">TASK 1 · SUBTASK MULTI-TURN CONTROL · YAM 3-CAM</div>
            <p class="cpt-task-desc">
              Short 4&ndash;10 turn windows augmented with virtual base-frame rotations <code>R<sub>z</sub>(&theta;)</code> ground synchronized overhead + dual-wrist views directly into relative <code>&Delta;EEF</code> JSON targets.
            </p>
            <pre class="tok-json-out"><span class="tok-role">[User t+${turnIdx}]</span> <span class="tok-muted">[head] [l_wrist] [r_wrist] + measured pose</span>
<span class="tok-role">[Asst t+${turnIdx}]</span> <span class="tok-think">&lt;think&gt;Pick carrot &rarr; left tray (step ${turnIdx + 1}/3)&lt;/think&gt;</span>
<span class="tok-num">${turnJsons[turnIdx]}</span></pre>
          </div>
        `;
      } else if (curTask === 't2') {
        const pulseAfter = subStep % 2 === 1;
        stageEl.innerHTML = `
          <div class="cpt-visual-frame">
            <div class="cpt-idm-pair">
              <div class="cpt-cam-wrap">
                <img src="media/method/cpt_t2_before.jpg" alt="AgileX Before frame t">
                <span class="cpt-cam-tag">Before (t)</span>
                <svg class="cpt-overlay-svg" viewBox="0 0 290 288" preserveAspectRatio="none">
                  <circle cx="160" cy="193" r="8" fill="${pal.bg}" stroke="${pal.accent}" stroke-width="2.5"/>
                </svg>
              </div>
              <div class="cpt-cam-wrap">
                <img src="media/method/cpt_t2_after.jpg" alt="AgileX After frame t plus delta">
                <span class="cpt-cam-tag is-accent">After (t+&Delta;t)</span>
                <svg class="cpt-overlay-svg" viewBox="0 0 290 288" preserveAspectRatio="none">
                  <circle cx="160" cy="193" r="6" fill="none" stroke="${pal.bg}" stroke-width="2" stroke-dasharray="3 2"/>
                  <line x1="160" y1="193" x2="${pulseAfter ? 116 : 138}" y2="${pulseAfter ? 219 : 206}" stroke="${pal.accent}" stroke-width="3.5"/>
                  <circle cx="${pulseAfter ? 116 : 138}" cy="${pulseAfter ? 219 : 206}" r="8" fill="${pal.accent}" stroke="${pal.bg}" stroke-width="2"/>
                </svg>
              </div>
            </div>
          </div>
          <div class="cpt-copy-col">
            <div class="cpt-task-kicker">TASK 2 · VISUAL INVERSE DYNAMICS (IDM) · AGILEX</div>
            <p class="cpt-task-desc">
              Given consecutive <strong>Before (t)</strong> and <strong>After (t+&Delta;t)</strong> multi-camera observations, the backbone infers the exact 3D bimanual <code>&Delta;EEF</code> displacement that caused the observed pixel transition.
            </p>
            <pre class="tok-json-out"><span class="tok-role">[User]</span> <span class="tok-muted">BEFORE(t) &rarr; AFTER(t+&Delta;t) [head, wrists]</span>
<span class="tok-role">[Asst]</span> {
  <span class="tok-key">"left_arm"</span>:  {<span class="tok-key">"x"</span>:<span class="tok-num">-4.4</span>, <span class="tok-key">"y"</span>:<span class="tok-num">+7.6</span>, <span class="tok-key">"z"</span>:<span class="tok-num">-1.5</span>, <span class="tok-key">"yaw"</span>:<span class="tok-num">0.17</span>},
  <span class="tok-key">"right_arm"</span>: {<span class="tok-key">"x"</span>:<span class="tok-num">+1.1</span>, <span class="tok-key">"y"</span>:<span class="tok-num">+8.2</span>, <span class="tok-key">"z"</span>:<span class="tok-num">-4.9</span>, <span class="tok-key">"yaw"</span>:<span class="tok-num">0.14</span>}
}</pre>
          </div>
        `;
      } else if (curTask === 't3') {
        const kStep = (subStep % 4) + 1; // 1..4
        const wps = [
          { x: 216, y: 196, lbl: 'Δq1 grasp',  json: '{"right_arm":{"x":-1.0,"y":-2.7,"z":+1.5},"right_gripper":{"width":-7.1}}' },
          { x: 266, y: 146, lbl: 'Δq2 lift',   json: '{"right_arm":{"x":-3.6,"y":-14.0,"z":+3.4}}' },
          { x: 316, y: 162, lbl: 'Δq3 align',  json: '{"right_arm":{"x":+3.8,"y":-1.2,"z":-3.2}}' },
          { x: 350, y: 208, lbl: 'Δq4 open',   json: '{"right_arm":{"x":0.0,"y":0.0,"z":-1.1},"right_gripper":{"width":+7.1}}' }
        ];
        const vis = wps.slice(0, kStep);
        stageEl.innerHTML = `
          <div class="cpt-visual-frame">
            <div class="cpt-cam-wrap">
              <img src="media/method/cpt_t3_galaxea.jpg" alt="Galaxea R1 multi-step waypoint lookahead">
              <span class="cpt-cam-tag">Galaxea R1 &middot; Step ${kStep}/4</span>
              <svg class="cpt-overlay-svg" viewBox="0 0 512 258" preserveAspectRatio="none">
                <polyline points="${vis.map(w => `${w.x},${w.y}`).join(' ')}" fill="none" stroke="${pal.bg}" stroke-width="5" stroke-opacity="0.85"/>
                <polyline points="${vis.map(w => `${w.x},${w.y}`).join(' ')}" fill="none" stroke="${pal.accent}" stroke-width="3"/>
                ${vis.map((w, i) => `
                  <circle cx="${w.x}" cy="${w.y}" r="${i === kStep - 1 ? 8 : 5.5}" fill="${i === kStep - 1 ? pal.accent : pal.bg}" stroke="${pal.ink}" stroke-width="2"/>
                  <rect x="${w.x - 32}" y="${w.y - 26}" width="64" height="16" rx="2" fill="${pal.ink}" fill-opacity="0.86"/>
                  <text x="${w.x}" y="${w.y - 15}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="${pal.bg}">${w.lbl}</text>
                `).join('')}
              </svg>
            </div>
          </div>
          <div class="cpt-copy-col">
            <div class="cpt-task-kicker">TASK 3 · MULTI-STEP WAYPOINT PLANNING · K = 4</div>
            <p class="cpt-task-desc">
              From a single tabletop observation and goal prompt, predicts <strong>K = 3&ndash;4 consecutive future macro waypoints</strong> (grasp &rarr; lift arc &rarr; align &rarr; release) to build multi-step kinematic lookahead.
            </p>
            <pre class="tok-json-out"><span class="tok-role">[Asst · K=4 Waypoints]</span>
${wps.map((w, i) => `<span class="${i === kStep - 1 ? 'tok-num' : 'tok-muted'}">${i === kStep - 1 ? '▸ ' : '  '}${w.lbl}: ${w.json}</span>`).join('\n')}</pre>
          </div>
        `;
      } else {
        const atTarget = subStep % 2 === 1;
        // Exact calibrated [0,1000] -> 448x220 pixel coordinates
        const x1 = 321.7, y1 = 77.7;
        const x2 = 283.1, y2 = 113.8;
        const cx = atTarget ? x2 : x1;
        const cy = atTarget ? y2 : y1;
        stageEl.innerHTML = `
          <div class="cpt-visual-frame">
            <div class="cpt-cam-wrap">
              <img src="media/method/cpt_t4_droid.jpg" alt="DROID calibrated 2D-3D pose grounding">
              <span class="cpt-cam-tag">DROID &middot; 2D [0,1000] &harr; 3D Base</span>
              <svg class="cpt-overlay-svg" viewBox="0 0 448 220" preserveAspectRatio="none">
                <line x1="74" y1="168" x2="${cx}" y2="${cy}" stroke="${pal.bg}" stroke-width="1.6" stroke-dasharray="4 3"/>
                <line x1="74" y1="168" x2="108" y2="156" stroke="${pal.brick}" stroke-width="2.4"/>
                <line x1="74" y1="168" x2="50" y2="154" stroke="${pal.accent}" stroke-width="2.4"/>
                <line x1="74" y1="168" x2="74" y2="132" stroke="${pal.bg}" stroke-width="2.4"/>
                <circle cx="74" cy="168" r="3.5" fill="${pal.bg}" stroke="${pal.ink}" stroke-width="1.5"/>
                <circle cx="${x1}" cy="${y1}" r="5" fill="none" stroke="${pal.bg}" stroke-width="1.8" stroke-dasharray="3 2"/>
                <line x1="${cx - 14}" y1="${cy}" x2="${cx + 14}" y2="${cy}" stroke="${pal.accent}" stroke-width="2"/>
                <line x1="${cx}" y1="${cy - 14}" x2="${cx}" y2="${cy + 14}" stroke="${pal.accent}" stroke-width="2"/>
                <circle cx="${cx}" cy="${cy}" r="7" fill="none" stroke="${pal.bg}" stroke-width="2.2"/>
                <rect x="${cx - 42}" y="${cy + 11}" width="84" height="16" rx="2" fill="${pal.ink}" fill-opacity="0.88"/>
                <text x="${cx}" y="${cy + 22}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.bg}">${atTarget ? '[632, 462]' : '[718, 349]'}</text>
              </svg>
            </div>
          </div>
          <div class="cpt-copy-col">
            <div class="cpt-task-kicker">TASK 4 · CALIBRATED 2D&ndash;3D POSE GROUNDING · DROID</div>
            <p class="cpt-task-desc">
              Jointly predicts normalized <code>[0, 1000]</code> 2D gripper pixel coordinates and 3D base-frame <code>&Delta;EEF</code> actions, fusing visual pointing directly with metric hand&ndash;eye kinematics.
            </p>
            <pre class="tok-json-out"><span class="tok-role">[Asst · Calibrated 2D&ndash;3D Pair]</span>
{
  <span class="tok-key">"current_point_2d"</span>: <span class="tok-num">[718, 349]</span>,
  <span class="tok-key">"target_point_2d"</span>:  <span class="tok-num">[632, 462]</span>,
  <span class="tok-key">"action"</span>: {<span class="tok-key">"arm"</span>:{<span class="tok-key">"x"</span>:<span class="tok-num">+6.6</span>,<span class="tok-key">"y"</span>:<span class="tok-num">-0.6</span>,<span class="tok-key">"z"</span>:<span class="tok-num">-8.1</span>,<span class="tok-key">"pitch"</span>:<span class="tok-num">0.15</span>}}
}</pre>
          </div>
        `;
      }
    }

    tabs.forEach(t => {
      t.addEventListener('click', () => {
        curTask = t.dataset.cptTask;
        subStep = 0;
        render();
      });
    });

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        playing = !playing;
        playBtn.textContent = playing ? 'Pause' : 'Play';
        playBtn.classList.toggle('active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
      });
    }

    render();
    setInterval(() => {
      if (!playing) return;
      subStep += 1;
      if (subStep > 0 && subStep % 4 === 0) {
        const idx = ORDER.indexOf(curTask);
        curTask = ORDER[(idx + 1) % ORDER.length];
        subStep = 0;
      }
      render();
    }, 1500);
  }

  /* ========================================================================
     11. SECTION 03.3 — STAGE 2 278K CO-SFT LIVE REPLAY FILTERING ANIMATOR
     ======================================================================== */
  function initMethodSFT() {
    const stageEl = document.getElementById('sft-stage');
    const caseTabs = Array.from(document.querySelectorAll('[data-sft-case]'));
    const modeBtns = Array.from(document.querySelectorAll('[data-sft-mode]'));
    const playBtn = document.getElementById('sft-play-btn');
    if (!stageEl || !caseTabs.length) return;

    const CASES = {
      pass: {
        img: 'media/method/sft_pass_drawer.jpg',
        pillCls: 'is-pass',
        pillTxt: '✔ VERIFIED SUCCESS · KEPT',
        kicker: 'CASE 1 · CLOSED-LOOP PHYSICS PASS (99.9% LIBERO REPLAY)',
        desc: 'Candidate macro-setpoints re-executed closed-loop inside MuJoCo / Isaac Sim satisfy the task predicate within budget. Every productive turn trains with full cross-entropy supervision (<code>loss_mask = 1</code>).',
        turns: [
          { t: 'T1', s: 'Approach', cls: 'is-active' },
          { t: 'T2', s: 'Grasp',    cls: 'is-active' },
          { t: 'T3', s: 'Lift',     cls: 'is-active' },
          { t: 'T4', s: 'Place',    cls: 'is-active' },
          { t: 'T5', s: 'Solved ✔', cls: 'is-active' }
        ],
        thinkJson: '<think>Place ketchup into drawer: shift (-1.4x, +2.8y, -4.2z), open jaws.</think>\n{"arm":{"x":-1.4,"y":2.8,"z":-4.2,"roll":0.0,"pitch":0.02,"yaw":-0.04},"gripper":{"width":+8.0}}',
        fastJson:  '<think></think>\n{"arm":{"x":-1.4,"y":2.8,"z":-4.2,"roll":0.0,"pitch":0.02,"yaw":-0.04},"gripper":{"width":+8.0}}'
      },
      fail: {
        img: 'media/method/sft_fail_rim.jpg',
        pillCls: 'is-fail',
        pillTxt: '✘ FAILED REPLAY · DISCARDED',
        kicker: 'CASE 2 · REPLAY REJECTION GATE (ZERO IMITATION POISONING)',
        desc: 'If geometric tokenization or contact drift causes a rim hit or timeout under live physics feedback, the entire candidate trajectory is rejected before Co-SFT &mdash; preventing open-loop imitation drift.',
        turns: [
          { t: 'T1', s: 'Approach', cls: 'is-drop' },
          { t: 'T2', s: 'Grasp',    cls: 'is-drop' },
          { t: 'T3', s: 'Rim Hit',  cls: 'is-masked' },
          { t: 'T4', s: 'Dropped',  cls: 'is-drop' },
          { t: 'T5', s: 'Reject ✘', cls: 'is-masked' }
        ],
        thinkJson: '// Episode failed simulator predicate at T18 (rim collision)\n// Action: DISCARDED from 278K Co-SFT pool (0 gradient updates)',
        fastJson:  '// Episode failed simulator predicate at T18 (rim collision)\n// Action: DISCARDED from 278K Co-SFT pool (0 gradient updates)'
      },
      stall: {
        img: 'media/method/sft_stall_wrist.jpg',
        pillCls: 'is-mask',
        pillTxt: '◐ JAMMED TURN · CE loss_mask = 0',
        kicker: 'CASE 3 · CONTACT-JAMMED RECOVERY MASKING (KEEP CONTEXT)',
        desc: 'When a gripper momentarily stalls against drawer hardware before recovering, its multi-camera RGB frames remain in the 278K context history so the VLM learns recovery, while its stalled action is masked (<code>loss_mask = 0</code>).',
        turns: [
          { t: 'T7',  s: 'mask=1', cls: 'is-active' },
          { t: 'T8',  s: 'mask=1', cls: 'is-active' },
          { t: 'T9',  s: 'JAM m=0', cls: 'is-masked' },
          { t: 'T10', s: 'Recover', cls: 'is-active' },
          { t: 'T11', s: 'mask=1', cls: 'is-active' }
        ],
        thinkJson: '<think>Contact stall detected at drawer handle (T9 masked); pull (+0.2x, -4.6y, +0.4z).</think>\n{"arm":{"x":0.2,"y":-4.6,"z":0.4,"roll":0.0,"pitch":0.0,"yaw":0.0},"gripper":{"width":0.0}}',
        fastJson:  '<think></think>\n{"arm":{"x":0.2,"y":-4.6,"z":0.4,"roll":0.0,"pitch":0.0,"yaw":0.0},"gripper":{"width":0.0}}'
      }
    };

    const ORDER = ['pass', 'fail', 'stall'];
    let curCase = 'pass';
    let curMode = 'think';
    let scanIdx = 0;
    let playing = true;

    function render() {
      caseTabs.forEach(t => {
        const act = t.dataset.sftCase === curCase;
        t.classList.toggle('active', act);
        t.setAttribute('aria-selected', String(act));
      });
      modeBtns.forEach(b => {
        const act = b.dataset.sftMode === curMode;
        b.classList.toggle('active', act);
      });

      const c = CASES[curCase];
      const codeStr = curMode === 'think' ? c.thinkJson : c.fastJson;
      const modeTag = curMode === 'think' ? 'Dual-Mode: Compact Kinematic Think (~22 tok/turn)' : 'Dual-Mode: Zero-CoT Fast (0 thinking tokens)';

      stageEl.innerHTML = `
        <div class="sft-card-visual">
          <div class="sft-img-frame">
            <img src="${c.img}" alt="${c.pillTxt}">
            <span class="sft-verdict-pill ${c.pillCls}">${c.pillTxt}</span>
          </div>
          <div class="sft-timeline">
            ${c.turns.map((tn, i) => `
              <div class="sft-tcell ${tn.cls}${i === scanIdx % 5 ? ' anim-pulse' : ''}">
                <strong>${tn.t}</strong>
                <span>${tn.s}</span>
              </div>
            `).join('')}
          </div>
        </div>
        <div class="cpt-copy-col">
          <div class="cpt-task-kicker">${c.kicker}</div>
          <p class="cpt-task-desc">${c.desc}</p>
          <pre class="tok-json-out"><span class="tok-role">[278K Co-SFT · ${modeTag}]</span>
${codeStr.replace(/</g, '&lt;').replace(/>/g, '&gt;')}</pre>
        </div>
      `;
    }

    caseTabs.forEach(t => {
      t.addEventListener('click', () => { curCase = t.dataset.sftCase; scanIdx = 0; render(); });
    });
    modeBtns.forEach(b => {
      b.addEventListener('click', () => { curMode = b.dataset.sftMode; render(); });
    });
    if (playBtn) {
      playBtn.addEventListener('click', () => {
        playing = !playing;
        playBtn.textContent = playing ? 'Pause' : 'Play';
        playBtn.classList.toggle('active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
      });
    }

    render();
    setInterval(() => {
      if (!playing) return;
      scanIdx += 1;
      if (scanIdx % 5 === 0) {
        curCase = ORDER[(ORDER.indexOf(curCase) + 1) % ORDER.length];
      }
      render();
    }, 1100);
  }

  /* ========================================================================
     12. SECTION 03.4A — REAL FDPO STEP-BY-STEP RL PROGRESSION ANIMATION
     ======================================================================== */
  function initMethodFDPO() {
    const viewTabs = Array.from(document.querySelectorAll('[data-fdpo-view]'));
    const curveView = document.getElementById('fdpo-view-curve');
    const labView = document.getElementById('fdpo-view-lab');
    const curveCtrls = document.getElementById('fdpo-curve-ctrls');
    const metricTabs = Array.from(document.querySelectorAll('[data-rl-metric]'));
    const host = document.getElementById('rl-curve-host');
    const strip = document.getElementById('rl-readout-strip');
    const playBtn = document.getElementById('rl-play-btn');
    const slider = document.getElementById('rl-step-slider');
    const stepOut = document.getElementById('rl-step-readout');

    if (!host || !slider) return;

    let activeView = 'curve';
    let metric = 'overall';
    let stepIdx = 7; // starts at Step 40, animates if user plays
    let playing = true;

    function setView(v) {
      activeView = v;
      viewTabs.forEach(t => {
        const act = t.dataset.fdpoView === v;
        t.classList.toggle('active', act);
        t.setAttribute('aria-selected', String(act));
      });
      if (curveView) curveView.classList.toggle('is-hidden', v !== 'curve');
      if (labView) labView.classList.toggle('is-hidden', v !== 'lab');
      if (curveCtrls) curveCtrls.style.visibility = v === 'curve' ? 'visible' : 'hidden';
    }

    function interpAtHour(hs, ys, targetH) {
      let lastY = ys[0];
      let lastH = hs[0];
      for (let i = 0; i < hs.length; i++) {
        if (hs[i] <= targetH + 0.01) { lastY = ys[i]; lastH = hs[i]; }
      }
      return { h: lastH, y: lastY };
    }

    function renderCurve() {
      const pal = getPal();
      const curStep = RL_CURVES.steps[stepIdx];
      const curHour = RL_CURVES.fdpo.h[stepIdx];
      if (stepOut) stepOut.textContent = String(curStep);
      slider.value = String(stepIdx);

      const maxH = 11.6;
      const fdpoNow = RL_CURVES.fdpo.o[stepIdx];
      const dapoNow = interpAtHour(RL_CURVES.dapo.h, RL_CURVES.dapo.o, curHour).y;
      const nesoNow = interpAtHour(RL_CURVES.neso.h, RL_CURVES.neso.o, curHour).y;

      if (metric === 'hard') {
        const W = 710, H = 228, padL = 44, padR = 16, topY = 26, botY = 186;
        const plotW = W - padL - padR;
        const plotH = botY - topY;
        const yOf = v => botY - (v / 100) * plotH;
        const prog = Math.max(0.15, (stepIdx + 1) / 8);
        const groups = RL_CURVES.hardBars;
        const slotW = plotW / groups.length;
        const bw = 20;

        const barsSvg = groups.map((g, gi) => {
          const cx = padL + (gi + 0.5) * slotW;
          const vals = [
            { v: g.s0, col: pal.stone, txt: pal.muted },
            { v: g.s0 + (g.neso - g.s0) * prog, col: pal.faint, txt: pal.muted },
            { v: g.s0 + (g.dapo - g.s0) * prog, col: pal.seriesMid, txt: pal.ink },
            { v: g.s0 + (g.fdpo - g.s0) * prog, col: pal.accent, txt: pal.accent }
          ];
          return vals.map((b, bi) => {
            const x = cx + (bi - 2) * (bw + 3) + 1.5;
            const y = yOf(b.v);
            const h = Math.max(2, botY - y);
            return `
              <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="1" fill="${b.col}"/>
              ${bi === 3 ? `<text x="${(x + bw / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.6" font-weight="500" fill="${pal.accent}">${b.v.toFixed(1)}%</text>` : ''}
            `;
          }).join('') + `
            <text x="${cx.toFixed(1)}" y="${botY + 15}" text-anchor="middle" font-family="Inter, sans-serif" font-size="9.5" font-weight="500" fill="${pal.ink}">${g.label}</text>
            <text x="${cx.toFixed(1)}" y="${botY + 28}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.8" fill="${pal.muted}">${g.sub}</text>
          `;
        }).join('');

        host.innerHTML = `
          <svg viewBox="0 0 ${W} ${H}" width="100%">
            <text x="${padL}" y="13" font-family="JetBrains Mono, monospace" font-size="8.4" fill="${pal.muted}">UNSEEN LAYOUTS &amp; MULTI-STAGE HARD SKILLS (S0 → STEP ${curStep} · S0 / NESO / DAPO / FDPO)</text>
            ${[0, 25, 50, 75, 100].map(v => `
              <line x1="${padL}" y1="${yOf(v).toFixed(1)}" x2="${W - padR}" y2="${yOf(v).toFixed(1)}" stroke="${v === 0 ? pal.ink : pal.rule}" stroke-opacity="${v === 0 ? 0.35 : 1}" stroke-dasharray="${v === 0 ? '' : '2 3'}"/>
              <text x="${padL - 7}" y="${(yOf(v) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.2" fill="${pal.muted}">${v}%</text>
            `).join('')}
            ${barsSvg}
          </svg>
        `;
      } else if (metric === 'tasks') {
        // Side-by-side Align Blocks & General Pickup curves revealed up to curHour
        const W = 710, H = 216, topY = 26, botY = 180;
        const panels = [
          { title: 'Align Blocks (Tool Sweep)', x0: 42, x1: 342, pear: 78.8, minY: 55, maxY: 100, key: 'align' },
          { title: 'General Pickup (Diverse Objects)', x0: 394, x1: 694, pear: 71.2, minY: 35, maxY: 90, key: 'pickup' }
        ];
        const svgPanels = panels.map(p => {
          const pw = p.x1 - p.x0;
          const xOf = h => p.x0 + (h / maxH) * pw;
          const yOf = v => botY - ((v - p.minY) / (p.maxY - p.minY)) * (botY - topY);
          const fPts = RL_CURVES.fdpo.h.slice(0, stepIdx + 1).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.fdpo[p.key][i]).toFixed(1)}`).join(' ');
          const dPts = RL_CURVES.dapo.h.filter(h => h <= curHour + 0.45).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.dapo[p.key][i]).toFixed(1)}`).join(' ');
          const nPts = RL_CURVES.neso.h.filter(h => h <= curHour + 0.05).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.neso[p.key][i]).toFixed(1)}`).join(' ');
          const lastX = xOf(curHour);
          const lastY = yOf(RL_CURVES.fdpo[p.key][stepIdx]);
          return `
            <text x="${p.x0}" y="13" font-family="JetBrains Mono, monospace" font-size="8.4" font-weight="500" fill="${pal.ink}">${p.title}</text>
            <line x1="${p.x0}" y1="${botY}" x2="${p.x1}" y2="${botY}" stroke="${pal.ink}" stroke-opacity="0.35"/>
            <line x1="${p.x0}" y1="${yOf(p.pear).toFixed(1)}" x2="${p.x1}" y2="${yOf(p.pear).toFixed(1)}" stroke="${pal.faint}" stroke-width="1" stroke-dasharray="4 3"/>
            <text x="${p.x0 + 4}" y="${(yOf(p.pear) - 4).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="7.4" fill="${pal.muted}">PEAR-27B ${p.pear}%</text>
            <polyline points="${nPts}" fill="none" stroke="${pal.faint}" stroke-width="1.4" stroke-dasharray="3 2.5"/>
            <polyline points="${dPts}" fill="none" stroke="${pal.seriesMid}" stroke-width="1.7"/>
            <polyline points="${fPts}" fill="none" stroke="${pal.accent}" stroke-width="2.4"/>
            <circle cx="${lastX.toFixed(1)}" cy="${lastY.toFixed(1)}" r="3.8" fill="${pal.accent}"/>
            <text x="${Math.min(p.x1 - 4, lastX + 6).toFixed(1)}" y="${(lastY - 7).toFixed(1)}" text-anchor="${lastX > p.x1 - 48 ? 'end' : 'start'}" font-family="JetBrains Mono, monospace" font-size="8.6" font-weight="500" fill="${pal.accent}">${RL_CURVES.fdpo[p.key][stepIdx].toFixed(1)}%</text>
            <text x="${p.x0 - 6}" y="${(topY + 4).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.8" fill="${pal.muted}">${p.maxY}%</text>
            <text x="${p.x0 - 6}" y="${(botY + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.8" fill="${pal.muted}">${p.minY}%</text>
            <text x="${p.x0}" y="${H - 12}" font-family="JetBrains Mono, monospace" font-size="7.8" fill="${pal.muted}">0h</text>
            <text x="${p.x1}" y="${H - 12}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.8" fill="${pal.muted}">11.4h</text>
          `;
        }).join('');

        host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">${svgPanels}</svg>`;
      } else {
        // Overall RoboDojo-2 convergence vs wall-clock hours up to active Step
        const W = 710, H = 224, padL = 44, padR = 22, topY = 26, botY = 186;
        const plotW = W - padL - padR;
        const plotH = botY - topY;
        const minY = 48, maxY = 92;
        const xOf = h => padL + (h / maxH) * plotW;
        const yOf = v => botY - ((v - minY) / (maxY - minY)) * plotH;

        const fSliceH = RL_CURVES.fdpo.h.slice(0, stepIdx + 1);
        const fSliceO = RL_CURVES.fdpo.o.slice(0, stepIdx + 1);
        const fPts = fSliceH.map((h, i) => `${xOf(h).toFixed(1)},${yOf(fSliceO[i]).toFixed(1)}`).join(' ');

        const dPts = RL_CURVES.dapo.h.filter(h => h <= curHour + 0.45).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.dapo.o[i]).toFixed(1)}`).join(' ');
        const nPts = RL_CURVES.neso.h.filter(h => h <= curHour + 0.05).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.neso.o[i]).toFixed(1)}`).join(' ');
        const nsPts = RL_CURVES.noscah.h.filter(h => h <= curHour + 0.05).map((h, i) => `${xOf(h).toFixed(1)},${yOf(RL_CURVES.noscah.o[i]).toFixed(1)}`).join(' ');

        const curX = xOf(curHour);
        const curY = yOf(fdpoNow);

        host.innerHTML = `
          <svg viewBox="0 0 ${W} ${H}" width="100%">
            <text x="${padL}" y="13" font-family="JetBrains Mono, monospace" font-size="8.4" fill="${pal.muted}">ROBODOJO-2 OVERALL CONVERGENCE (9B ZERO-COT · WALL-CLOCK HOURS · STEP ${curStep})</text>
            ${[50, 60, 70, 80, 90].map(v => `
              <line x1="${padL}" y1="${yOf(v).toFixed(1)}" x2="${W - padR}" y2="${yOf(v).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <text x="${padL - 7}" y="${(yOf(v) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.2" fill="${pal.muted}">${v}%</text>
            `).join('')}
            <line x1="${padL}" y1="${botY}" x2="${W - padR}" y2="${botY}" stroke="${pal.ink}" stroke-opacity="0.35"/>

            <!-- PEAR-27B Reference Line -->
            <line x1="${padL}" y1="${yOf(75.0).toFixed(1)}" x2="${W - padR}" y2="${yOf(75.0).toFixed(1)}" stroke="${pal.faint}" stroke-width="1.1" stroke-dasharray="5 3.5"/>
            <text x="${W - padR}" y="${(yOf(75.0) - 5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8" fill="${pal.muted}">PEAR-27B xhigh (75.0%)</text>

            <!-- Active hour cursor -->
            <line x1="${curX.toFixed(1)}" y1="${topY}" x2="${curX.toFixed(1)}" y2="${botY}" stroke="${pal.accent}" stroke-opacity="0.25" stroke-dasharray="3 2"/>

            <!-- Curves -->
            <polyline points="${nsPts}" fill="none" stroke="${pal.brick}" stroke-width="1.3" stroke-dasharray="2 3"/>
            <polyline points="${nPts}" fill="none" stroke="${pal.faint}" stroke-width="1.6" stroke-dasharray="4 3"/>
            <polyline points="${dPts}" fill="none" stroke="${pal.seriesMid}" stroke-width="1.8"/>
            <polyline points="${fPts}" fill="none" stroke="${pal.accent}" stroke-width="2.6"/>

            ${fSliceH.map((h, i) => `<circle cx="${xOf(h).toFixed(1)}" cy="${yOf(fSliceO[i]).toFixed(1)}" r="${i === stepIdx ? 4.4 : 2.8}" fill="${pal.accent}"/>`).join('')}

            <!-- Live endpoint label -->
            <text x="${Math.min(W - padR - 4, curX + 8).toFixed(1)}" y="${(curY - 8).toFixed(1)}" text-anchor="${curX > W - 150 ? 'end' : 'start'}" font-family="JetBrains Mono, monospace" font-size="9.2" font-weight="600" fill="${pal.accent}">FDPO S${curStep}: ${fdpoNow.toFixed(2)}% (${curHour.toFixed(1)}h)</text>

            <!-- Inline legend bottom right -->
            <g font-family="JetBrains Mono, monospace" font-size="7.8">
              <line x1="${W - 350}" y1="${botY - 12}" x2="${W - 334}" y2="${botY - 12}" stroke="${pal.accent}" stroke-width="2.4"/>
              <text x="${W - 330}" y="${botY - 9}" fill="${pal.accent}" font-weight="500">FDPO (Ours)</text>
              <line x1="${W - 252}" y1="${botY - 12}" x2="${W - 236}" y2="${botY - 12}" stroke="${pal.seriesMid}" stroke-width="1.8"/>
              <text x="${W - 232}" y="${botY - 9}" fill="${pal.ink}">Binary DAPO</text>
              <line x1="${W - 154}" y1="${botY - 12}" x2="${W - 138}" y2="${botY - 12}" stroke="${pal.faint}" stroke-width="1.6" stroke-dasharray="4 2"/>
              <text x="${W - 134}" y="${botY - 9}" fill="${pal.muted}">Progress Neso</text>
              <line x1="${W - 60}" y1="${botY - 12}" x2="${W - 44}" y2="${botY - 12}" stroke="${pal.brick}" stroke-width="1.3" stroke-dasharray="2 2"/>
              <text x="${W - 40}" y="${botY - 9}" fill="${pal.brick}">w/o SCAH</text>
            </g>

            ${[0, 2, 4, 6, 8, 10, 11.4].map(h => `
              <text x="${xOf(h).toFixed(1)}" y="${botY + 15}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.2" fill="${pal.muted}">${h}h</text>
            `).join('')}
          </svg>
        `;
      }

      if (strip) {
        strip.innerHTML = `
          <div class="rl-ro-cell">
            <div class="rl-ro-k">FDPO (Step ${curStep} · ${curHour.toFixed(1)}h)</div>
            <div class="rl-ro-v is-accent">${fdpoNow.toFixed(2)}%</div>
            <div class="rl-ro-s">Align ${RL_CURVES.fdpo.align[stepIdx].toFixed(1)}% · Pickup ${RL_CURVES.fdpo.pickup[stepIdx].toFixed(1)}%</div>
          </div>
          <div class="rl-ro-cell">
            <div class="rl-ro-k">Binary DAPO (≤${curHour.toFixed(1)}h)</div>
            <div class="rl-ro-v">${dapoNow.toFixed(2)}%</div>
            <div class="rl-ro-s">Peak 81.04% @ 11.4h (Step 30)</div>
          </div>
          <div class="rl-ro-cell">
            <div class="rl-ro-k">Progress Neso (≤${curHour.toFixed(1)}h)</div>
            <div class="rl-ro-v">${nesoNow.toFixed(2)}%</div>
            <div class="rl-ro-s">Plateaus 81.04% → regresses 79.5%</div>
          </div>
          <div class="rl-ro-cell">
            <div class="rl-ro-k">FDPO Lead vs. PEAR-27B</div>
            <div class="rl-ro-v is-accent">${(fdpoNow - 75.0 >= 0 ? '+' : '')}${(fdpoNow - 75.0).toFixed(2)} pp</div>
            <div class="rl-ro-s">1/3 params · 0 CoT tokens</div>
          </div>
        `;
      }
    }

    viewTabs.forEach(t => t.addEventListener('click', () => setView(t.dataset.fdpoView)));
    metricTabs.forEach(t => {
      t.addEventListener('click', () => {
        metric = t.dataset.rlMetric;
        metricTabs.forEach(b => {
          const act = b === t;
          b.classList.toggle('active', act);
          b.setAttribute('aria-selected', String(act));
        });
        renderCurve();
      });
    });

    slider.addEventListener('input', () => {
      playing = false;
      if (playBtn) {
        playBtn.textContent = 'Play';
        playBtn.classList.remove('active');
        playBtn.setAttribute('aria-pressed', 'false');
      }
      stepIdx = Number(slider.value);
      renderCurve();
    });

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        playing = !playing;
        playBtn.textContent = playing ? 'Pause' : 'Play';
        playBtn.classList.toggle('active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
      });
    }

    setView('curve');
    renderCurve();

    setInterval(() => {
      if (!playing || activeView !== 'curve') return;
      stepIdx = (stepIdx + 1) % RL_CURVES.steps.length;
      renderCurve();
    }, 1350);
  }

  /* ========================================================================
     13. SECTION 03.4B — INTERACTIVE FDPO GAMMA CREDIT SIMULATOR
     ======================================================================== */
  function initFdpoLab() {
    const scenarioBtns = Array.from(document.querySelectorAll('.fdpo-tab[data-scenario]'));
    const gammaSlider = document.getElementById('gamma-slider');
    const gammaReadout = document.getElementById('gamma-readout');
    const legendEl = document.getElementById('fdpo-legend');
    const svgHost = document.getElementById('fdpo-svg-host');
    const verdictTitle = document.getElementById('fdpo-verdict-title');
    const verdictText = document.getElementById('fdpo-verdict-text');
    const liveStats = document.getElementById('fdpo-live-stats');

    if (!gammaSlider || !svgHost) return;

    const BETA = 0.5;
    let activeScenario = 'cycle';

    function computeFDPO(p, z, gamma, beta) {
      const T = p.length - 1;
      const m = new Array(p.length);
      m[0] = p[0];
      for (let t = 1; t < p.length; t++) m[t] = Math.max(m[t - 1], p[t]);
      const r = new Array(T);
      for (let t = 0; t < T; t++) {
        const term = (t === T - 1) ? z : 0;
        r[t] = term + beta * ((m[t + 1] - m[t]) + Math.min(0, p[t + 1] - p[t]));
      }
      const G = new Array(T);
      for (let t = 0; t < T; t++) {
        let acc = 0;
        for (let u = t; u < T; u++) acc += Math.pow(gamma, u - t) * r[u];
        G[t] = acc;
      }
      return { m, r, G };
    }

    function computeNaiveDeltaP(p, z, gamma, beta) {
      const T = p.length - 1;
      const r = new Array(T);
      for (let t = 0; t < T; t++) {
        const term = (t === T - 1) ? z : 0;
        r[t] = term + beta * (p[t + 1] - p[t]);
      }
      const G = new Array(T);
      for (let t = 0; t < T; t++) {
        let acc = 0;
        for (let u = t; u < T; u++) acc += Math.pow(gamma, u - t) * r[u];
        G[t] = acc;
      }
      return { r, G };
    }

    function renderCycle(gamma) {
      const pal = getPal();
      const p = [0.5, 0.1, 0.5, 0.1, 0.5, 0.1, 0.5];
      const labels = ['T0 Drop', 'T1 Re-grasp', 'T2 Drop', 'T3 Re-grasp', 'T4 Drop', 'T5 Re-grasp'];
      const fdpo = computeFDPO(p, 0, gamma, BETA);
      const naive = computeNaiveDeltaP(p, 0, gamma, BETA);
      const maxNaive = Math.max(...naive.G);
      const maxFdpo = Math.max(...fdpo.G);

      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-line" style="border-top:1.5px solid ${pal.ink};"></span>Raw progress p<sub>t</sub></span>
        <span class="legend-item"><span class="legend-line" style="border-top:1.5px dashed ${pal.muted};"></span>Monotone frontier m<sub>t</sub> = 0.50</span>
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.brick};"></span>Naive &Delta;p Reward-Hack Spike</span>
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.accent};"></span>FDPO Return G<sub>t</sub> (&le; 0)</span>
      `;

      const W = 720, topH = 100, botY = 128, botH = 172, padL = 46, padR = 18;
      const plotW = W - padL - padR;
      const T = labels.length;
      const xNode = i => padL + (i / T) * plotW;
      const yProg = v => 20 + (1 - v) * (topH - 34);
      const pPts = p.map((v, i) => `${xNode(i).toFixed(1)},${yProg(v).toFixed(1)}`).join(' ');
      const mPts = fdpo.m.map((v, i) => `${xNode(i).toFixed(1)},${yProg(v).toFixed(1)}`).join(' ');

      const maxAbs = Math.max(0.42, ...naive.G.map(Math.abs), ...fdpo.G.map(Math.abs));
      const zeroY = botY + 76;
      const scaleY = 60 / maxAbs;
      const slotW = plotW / T;
      const barW = Math.min(26, slotW * 0.25);

      let barsSvg = '';
      for (let t = 0; t < T; t++) {
        const cx = padL + (t + 0.5) * slotW;
        const gN = naive.G[t];
        const gF = fdpo.G[t];
        const nH = Math.max(2, Math.abs(gN) * scaleY);
        const nY = gN >= 0 ? zeroY - nH : zeroY;
        const fH = Math.max(2, Math.abs(gF) * scaleY);
        const fY = gF >= 0 ? zeroY - fH : zeroY;
        const isHack = gN > 0.001;
        barsSvg += `
          <rect x="${(cx - barW - 2.5).toFixed(1)}" y="${nY.toFixed(1)}" width="${barW.toFixed(1)}" height="${nH.toFixed(1)}" rx="1" fill="${isHack ? pal.brick : pal.stone}"/>
          <text x="${(cx - barW / 2 - 2.5).toFixed(1)}" y="${(gN >= 0 ? nY - 5 : nY + nH + 11).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.8" font-weight="${isHack ? '500' : '400'}" fill="${isHack ? pal.brick : pal.muted}">${gN >= 0 ? '+' : ''}${gN.toFixed(2)}</text>
          <rect x="${(cx + 2.5).toFixed(1)}" y="${fY.toFixed(1)}" width="${barW.toFixed(1)}" height="${fH.toFixed(1)}" rx="1" fill="${pal.accent}"/>
          <text x="${(cx + barW / 2 + 2.5).toFixed(1)}" y="${(gF >= 0 ? fY - 5 : fY + fH + 11).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.8" font-weight="500" fill="${pal.accent}">${gF.toFixed(2)}</text>
          <text x="${cx.toFixed(1)}" y="${botY + botH - 5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">${labels[t]}</text>
        `;
      }

      svgHost.innerHTML = `
        <svg viewBox="0 0 ${W} ${botY + botH + 4}" width="100%">
          <text x="${padL}" y="11" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">TRAJECTORY PROGRESS p(t) VS. HIGH-WATERMARK FRONTIER m(t) = 0.50</text>
          <line x1="${padL}" y1="${yProg(0.5)}" x2="${W - padR}" y2="${yProg(0.5)}" stroke="${pal.rule}" stroke-dasharray="3 3"/>
          <line x1="${padL}" y1="${yProg(0)}" x2="${W - padR}" y2="${yProg(0)}" stroke="${pal.rule}"/>
          <text x="${padL - 8}" y="${yProg(0.5) + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.5</text>
          <text x="${padL - 8}" y="${yProg(0.1) + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.1</text>
          <polyline points="${pPts}" fill="none" stroke="${pal.ink}" stroke-width="1.5"/>
          <polyline points="${mPts}" fill="none" stroke="${pal.muted}" stroke-width="1.5" stroke-dasharray="5 4"/>
          ${p.map((v, i) => `<circle cx="${xNode(i).toFixed(1)}" cy="${yProg(v).toFixed(1)}" r="3" fill="${v < 0.5 ? pal.brick : pal.ink}"/>`).join('')}
          <text x="${padL}" y="${botY + 5}" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">PER-TURN DISCOUNTED RETURN G(t)  (γ = ${gamma.toFixed(2)}, β = 0.50)</text>
          <line x1="${padL}" y1="${zeroY}" x2="${W - padR}" y2="${zeroY}" stroke="${pal.ink}" stroke-opacity="0.35"/>
          <text x="${padL - 8}" y="${zeroY + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.0</text>
          ${barsSvg}
        </svg>
      `;

      verdictTitle.textContent = `PROPOSITION 1 · OSCILLATION IMMUNITY (γ = ${gamma.toFixed(2)})`;
      verdictText.textContent = `At γ = ${gamma.toFixed(2)}, Naive Δp awards +${maxNaive.toFixed(3)} spurious credit on every re-grasp cycle; FDPO freezes m_t at 0.50 so every oscillation turn satisfies G_t ≤ ${maxFdpo.toFixed(3)} (≤ 0).`;
      liveStats.innerHTML = `
        <div><div class="fdpo-ro-k">Naive Max Re-Grasp</div><div class="fdpo-ro-v is-err">+${maxNaive.toFixed(3)}</div></div>
        <div><div class="fdpo-ro-k">FDPO Max Cycle G<sub>t</sub></div><div class="fdpo-ro-v is-accent">${maxFdpo.toFixed(3)}</div></div>
      `;
    }

    function renderFailed(gamma) {
      const pal = getPal();
      const p = [0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
      const fdpo = computeFDPO(p, 0, gamma, BETA);
      const T = 12;
      const meanG = fdpo.G.reduce((a, b) => a + b, 0) / T;
      const prefixPeak = fdpo.G[3];

      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-line" style="border-top:1.5px solid ${pal.ink};"></span>Stage-1 Frontier (0 &rarr; 0.5 at T3)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.accent};"></span>FDPO Productive Prefix (G<sub>t</sub> &gt; &mu;)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.stone};"></span>Stalled Turns (A&#770; &lt; 0)</span>
        <span class="legend-item"><span class="legend-line" style="border-top:1.5px dashed ${pal.brick};"></span>Binary DAPO (0.00 &rarr; 40.1% waste)</span>
      `;

      const W = 720, topH = 94, botY = 120, botH = 172, padL = 46, padR = 18;
      const plotW = W - padL - padR;
      const xNode = i => padL + (i / T) * plotW;
      const yProg = v => 20 + (1 - v) * (topH - 30);
      const pPts = p.map((v, i) => `${xNode(i).toFixed(1)},${yProg(v).toFixed(1)}`).join(' ');
      const baseY = botY + 138;
      const scaleY = 102 / 0.30;
      const slotW = plotW / T;
      const barW = Math.min(28, slotW * 0.48);

      let barsSvg = '';
      for (let t = 0; t < T; t++) {
        const cx = padL + (t + 0.5) * slotW;
        const gF = fdpo.G[t];
        const fH = gF > 0 ? Math.max(4, gF * scaleY) : 2.5;
        const isPrefix = t <= 3;
        barsSvg += `
          <rect x="${(cx - barW / 2).toFixed(1)}" y="${(baseY - fH).toFixed(1)}" width="${barW.toFixed(1)}" height="${fH.toFixed(1)}" rx="1" fill="${isPrefix ? pal.accent : pal.stone}"/>
          <text x="${cx.toFixed(1)}" y="${(baseY - fH - 5).toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.4" font-weight="${isPrefix ? '500' : '400'}" fill="${isPrefix ? pal.accent : pal.muted}">${gF.toFixed(2)}</text>
          <text x="${cx.toFixed(1)}" y="${baseY + 15}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.6" fill="${pal.muted}">T${t}</text>
        `;
      }

      const meanLineY = baseY - meanG * scaleY;
      svgHost.innerHTML = `
        <svg viewBox="0 0 ${W} ${botY + botH}" width="100%">
          <text x="${padL}" y="11" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">FAILED MULTI-STAGE EPISODE (z = 0): STAGE 1 REACHED AT T3, THEN STALLS T4–T11</text>
          <rect x="${xNode(0).toFixed(1)}" y="17" width="${(xNode(4) - xNode(0)).toFixed(1)}" height="${topH - 20}" fill="${pal.accentSoft}"/>
          <rect x="${xNode(4).toFixed(1)}" y="17" width="${(xNode(12) - xNode(4)).toFixed(1)}" height="${topH - 20}" fill="${pal.brickSoft}"/>
          <text x="${((xNode(0) + xNode(4)) / 2).toFixed(1)}" y="32" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.4" font-weight="500" fill="${pal.accent}">Productive Prefix (T0–T3)</text>
          <text x="${((xNode(4) + xNode(12)) / 2).toFixed(1)}" y="32" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.4" font-weight="500" fill="${pal.brick}">Stalled Post-Milestone (Â &lt; 0)</text>
          <line x1="${padL}" y1="${yProg(0)}" x2="${W - padR}" y2="${yProg(0)}" stroke="${pal.rule}"/>
          <text x="${padL - 8}" y="${yProg(0.5) + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.5</text>
          <text x="${padL - 8}" y="${yProg(0) + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.0</text>
          <polyline points="${pPts}" fill="none" stroke="${pal.ink}" stroke-width="1.8"/>
          <text x="${padL}" y="${botY + 7}" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">FDPO TURN RETURN G(t) VS. BINARY DAPO (FLAT 0.00 ZERO-SIGNAL)</text>
          <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="${pal.brick}" stroke-width="1.2" stroke-dasharray="4 3"/>
          <line x1="${padL}" y1="${meanLineY.toFixed(1)}" x2="${W - padR}" y2="${meanLineY.toFixed(1)}" stroke="${pal.ink}" stroke-width="1" stroke-dasharray="4 3"/>
          <text x="${W - padR}" y="${(meanLineY - 5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="500" fill="${pal.ink}">Group mean μ = ${meanG.toFixed(3)} (T4–T11 receive negative advantage)</text>
          ${barsSvg}
        </svg>
      `;

      verdictTitle.textContent = `PREFIX PRESERVATION WITHOUT STALL REWARDS (γ = ${gamma.toFixed(2)})`;
      verdictText.textContent = `At γ = ${gamma.toFixed(2)}, FDPO preserves decaying prefix credit (peak +${prefixPeak.toFixed(2)} at T3 vs. mean ${meanG.toFixed(3)}) while pushing stalled turns negative — cutting all-fail waste from 40.1% (Binary DAPO) to 7.0%.`;
      liveStats.innerHTML = `
        <div><div class="fdpo-ro-k">Binary DAPO Waste</div><div class="fdpo-ro-v is-err">40.1%</div></div>
        <div><div class="fdpo-ro-k">FDPO All-Fail Waste</div><div class="fdpo-ro-v is-accent">7.0% (−5.7×)</div></div>
      `;
    }

    function renderBinary(gamma) {
      const pal = getPal();
      const pFast = [0, 0, 0, 0, 0, 0, 1];
      const pSlow = new Array(15).fill(0);
      pSlow[14] = 1;
      const fdpoFast = computeFDPO(pFast, 1, gamma, BETA);
      const fdpoSlow = computeFDPO(pSlow, 1, gamma, BETA);
      const meanFast = fdpoFast.G.reduce((a, b) => a + b, 0) / fdpoFast.G.length;
      const meanSlow = fdpoSlow.G.reduce((a, b) => a + b, 0) / fdpoSlow.G.length;
      const speedBonus = ((meanFast - meanSlow) / meanSlow) * 100;

      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.accent};"></span>FDPO Concise 6-Turn Win</span>
        <span class="legend-item"><span class="legend-swatch" style="background:${pal.stone};border:1px solid ${pal.faint};"></span>FDPO Sluggish 14-Turn Win</span>
        <span class="legend-item"><span class="legend-line" style="border-top:1.5px dashed ${pal.muted};"></span>Binary RL (Flat 1.00 — zero speed preference)</span>
      `;

      const W = 720, H = 290, padL = 46, padR = 18, topY = 26, botY = 250;
      const plotW = W - padL - padR;
      const plotH = botY - topY;
      const maxVal = 1.62;
      const yOf = v => botY - (v / maxVal) * plotH;
      const slot = plotW / 14;

      const fastBars = fdpoFast.G.map((g, t) => {
        const x = padL + t * slot + 4;
        const bw = slot * 0.38;
        const h = (g / maxVal) * plotH;
        return `<rect x="${x.toFixed(1)}" y="${(botY - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${pal.accent}"/>`;
      }).join('');

      const slowBars = fdpoSlow.G.map((g, t) => {
        const x = padL + t * slot + slot * 0.46 + 4;
        const bw = slot * 0.36;
        const h = (g / maxVal) * plotH;
        return `
          <rect x="${x.toFixed(1)}" y="${(botY - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${pal.stone}" stroke="${pal.faint}" stroke-width="0.6"/>
          <text x="${(padL + (t + 0.5) * slot).toFixed(1)}" y="${botY + 15}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.5" fill="${pal.muted}">T${t}</text>
        `;
      }).join('');

      svgHost.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" width="100%">
          <text x="${padL}" y="13" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">PROPOSITION 2: EXACT BINARY SHARPNESS G(t) = (1 + β)γ^(T−1−t)z</text>
          <line x1="${padL}" y1="${yOf(1.5).toFixed(1)}" x2="${W - padR}" y2="${yOf(1.5).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <line x1="${padL}" y1="${yOf(1.0).toFixed(1)}" x2="${W - padR}" y2="${yOf(1.0).toFixed(1)}" stroke="${pal.muted}" stroke-width="1.2" stroke-dasharray="5 4"/>
          <line x1="${padL}" y1="${yOf(0.5).toFixed(1)}" x2="${W - padR}" y2="${yOf(0.5).toFixed(1)}" stroke="${pal.rule}" stroke-dasharray="2 3"/>
          <line x1="${padL}" y1="${botY}" x2="${W - padR}" y2="${botY}" stroke="${pal.ink}" stroke-opacity="0.35"/>
          <text x="${padL - 8}" y="${(yOf(1.5) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">1.50</text>
          <text x="${padL - 8}" y="${(yOf(1.0) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">1.00</text>
          <text x="${padL - 8}" y="${(yOf(0.5) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.50</text>
          <text x="${padL - 8}" y="${botY + 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="${pal.muted}">0.00</text>
          <text x="${W - padR}" y="${(yOf(1.0) - 5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="${pal.muted}">Binary RL: flat 1.00 (no temporal gradient)</text>
          ${fastBars}${slowBars}
          <line x1="${padL}" y1="${yOf(meanFast).toFixed(1)}" x2="${(padL + (6 / 14) * plotW).toFixed(1)}" y2="${yOf(meanFast).toFixed(1)}" stroke="${pal.accent}" stroke-width="1.5" stroke-dasharray="3 2"/>
          <text x="${(padL + (6 / 14) * plotW + 7).toFixed(1)}" y="${(yOf(meanFast) + 3).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="8.8" font-weight="500" fill="${pal.accent}">6-turn mean: ${meanFast.toFixed(3)}</text>
          <line x1="${padL}" y1="${yOf(meanSlow).toFixed(1)}" x2="${W - padR}" y2="${yOf(meanSlow).toFixed(1)}" stroke="${pal.muted}" stroke-width="1.3" stroke-dasharray="3 2"/>
          <text x="${W - padR}" y="${(yOf(meanSlow) - 5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" font-weight="500" fill="${pal.muted}">14-turn mean: ${meanSlow.toFixed(3)}</text>
          <text x="${(padL + W - padR) / 2}" y="${H - 4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.4" fill="${pal.muted}">Drag γ toward 1.00 to observe temporal preference vanish into flat credit</text>
        </svg>
      `;

      verdictTitle.textContent = `PROPOSITION 2 · BINARY TEMPORAL SHARPNESS (γ = ${gamma.toFixed(2)})`;
      verdictText.textContent = `At γ = ${gamma.toFixed(2)}, FDPO awards the concise 6-turn win ${meanFast.toFixed(3)} mean return vs. ${meanSlow.toFixed(3)} for the 14-turn win (+${speedBonus.toFixed(1)}% automatic speed advantage without hand-tuned length penalties).`;
      liveStats.innerHTML = `
        <div><div class="fdpo-ro-k">6-Turn Mean</div><div class="fdpo-ro-v is-accent">${meanFast.toFixed(3)}</div></div>
        <div><div class="fdpo-ro-k">Speed Lift vs. 14t</div><div class="fdpo-ro-v is-accent">+${speedBonus.toFixed(1)}%</div></div>
      `;
    }

    function updateLab() {
      const gamma = parseFloat(gammaSlider.value);
      gammaReadout.textContent = gamma.toFixed(2);
      if (activeScenario === 'cycle') renderCycle(gamma);
      else if (activeScenario === 'failed') renderFailed(gamma);
      else renderBinary(gamma);
    }

    scenarioBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        activeScenario = btn.dataset.scenario;
        scenarioBtns.forEach(b => {
          const isAct = b === btn;
          b.classList.toggle('active', isAct);
          b.setAttribute('aria-selected', String(isAct));
        });
        updateLab();
      });
    });

    gammaSlider.addEventListener('input', updateLab);
    updateLab();
  }

  /* ========================================================================
     14. SECTION 04 — TUFTE BENCHMARK & SYSTEM 2 -> 1 SLOPEGRAPH
     ======================================================================== */
  function initBenchmarks() {
    const tabs = Array.from(document.querySelectorAll('[data-bench-view]'));
    const stage = document.getElementById('bench-stage');
    if (!tabs.length || !stage) return;

    function renderCotView() {
      const pal = getPal();
      stage.innerHTML = `
        <div class="bench-head-row">
          <h3 class="bench-title">System 2 &rarr; System 1 Internalization</h3>
          <span class="bench-unit">LIBERO-2000 &amp; OOD accuracy across reasoning budgets</span>
        </div>

        <div class="bench-summary-strip">
          <div class="bench-big">+0.35 pp</div>
          <p class="bench-summary-copy">
            Unadapted RL-only agents must compute 3D kinematics explicitly in verbose scratchpads &mdash; collapsing by <strong>&minus;52.5 pp</strong> when reasoning is throttled (PEAR-27B: 74.4% &rarr; 21.9%). Because Embodied CPT embeds hand&ndash;eye geometry directly into weights, <strong>SPAR-9B 0-CoT Fast (99.55%)</strong> surpasses Think mode (99.15%) at <strong>92.0 ms/step</strong> on LIBERO (2-cam 256&times;256).
          </p>
        </div>

        <div class="cot-grid">
          <div>
            <svg viewBox="0 0 430 266" width="100%" aria-label="Slopegraph comparing PEAR-27B collapse vs SPAR-9B lift when disabling CoT">
              <line x1="82" y1="28" x2="82" y2="226" stroke="${pal.ink}" stroke-opacity="0.28"/>
              <line x1="322" y1="28" x2="322" y2="226" stroke="${pal.ink}" stroke-opacity="0.28"/>
              <line x1="82" y1="34" x2="322" y2="34" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <line x1="82" y1="82" x2="322" y2="82" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <line x1="82" y1="130" x2="322" y2="130" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <line x1="82" y1="178" x2="322" y2="178" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <line x1="82" y1="226" x2="322" y2="226" stroke="${pal.rule}" stroke-dasharray="2 3"/>
              <text x="72" y="38" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.muted}">100%</text>
              <text x="72" y="86" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.muted}">75%</text>
              <text x="72" y="134" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.muted}">50%</text>
              <text x="72" y="182" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.muted}">25%</text>
              <text x="72" y="230" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="${pal.muted}">0%</text>
              <text x="82" y="15" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="500" fill="${pal.ink}">THINK / XHIGH COT</text>
              <text x="322" y="15" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="500" fill="${pal.ink}">0-COT / LOW COT</text>
              <path d="M 82 35.6 L 322 35.0" fill="none" stroke="${pal.accent}" stroke-width="2.4" stroke-linecap="square"/>
              <circle cx="82" cy="35.6" r="3.8" fill="${pal.accent}"/>
              <circle cx="322" cy="35.0" r="4.2" fill="${pal.accent}"/>
              <text x="94" y="53" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="500" fill="${pal.accent}">SPAR-9B · 99.15%</text>
              <text x="334" y="38" font-family="JetBrains Mono, monospace" font-size="10" font-weight="500" fill="${pal.accent}">99.55%</text>
              <text x="206" y="53" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="500" fill="${pal.accent}">(+0.35 pp)</text>
              <path d="M 82 83.2 L 322 184.0" fill="none" stroke="${pal.brick}" stroke-width="1.9" stroke-dasharray="5 4"/>
              <circle cx="82" cy="83.2" r="3.6" fill="${pal.brick}"/>
              <circle cx="322" cy="184.0" r="4.0" fill="${pal.brick}"/>
              <text x="94" y="102" font-family="JetBrains Mono, monospace" font-size="9.3" font-weight="500" fill="${pal.brick}">PEAR-27B · 74.4%</text>
              <text x="334" y="188" font-family="JetBrains Mono, monospace" font-size="10" font-weight="500" fill="${pal.brick}">21.9%</text>
              <text x="212" y="154" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="500" fill="${pal.brick}">−52.5 pp collapse</text>
              <text x="202" y="252" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.6" fill="${pal.muted}">Embodied CPT internalizes 3D hand–eye geometry directly into weights</text>
            </svg>
          </div>

          <div class="cot-table">
            <div class="cot-table-row">
              <div><span class="cot-row-name">SPAR-9B &middot; LIBERO-2000</span><span class="cot-row-sub">Think (~22 tok) &rarr; 0-CoT Fast</span></div>
              <div class="cot-row-vals"><span class="cot-pair">99.15% &rarr; 99.55%</span><span class="cot-delta is-pos">+0.40 pp</span></div>
            </div>
            <div class="cot-table-row">
              <div><span class="cot-row-name">SPAR-9B &middot; OOD LIBERO-Pro</span><span class="cot-row-sub">Think &rarr; 0-CoT Fast (4-OOD)</span></div>
              <div class="cot-row-vals"><span class="cot-pair">78.11% &rarr; 80.25%</span><span class="cot-delta is-pos">+2.14 pp</span></div>
            </div>
            <div class="cot-table-row">
              <div><span class="cot-row-name">SPAR-9B &middot; LIBERO-Plus</span><span class="cot-row-sub">7-perturbation OOD (1,400 eps)</span></div>
              <div class="cot-row-vals"><span class="cot-pair">89.71% &rarr; 89.64%</span><span class="cot-delta">Within 0.07 pp</span></div>
            </div>
            <div class="cot-table-row">
              <div><span class="cot-row-name">PEAR-27B &middot; Unadapted RL-Only</span><span class="cot-row-sub">xhigh CoT &rarr; low CoT</span></div>
              <div class="cot-row-vals"><span class="cot-pair">74.40% &rarr; 21.90%</span><span class="cot-delta is-err">&minus;52.5 pp drop</span></div>
            </div>
          </div>
        </div>
      `;
    }

    function renderBarView(viewKey) {
      const cfg = BENCH_VIEWS[viewKey];
      if (!cfg) return;

      const refHtml = cfg.refLine ? `
        <div class="tufte-ref-layer" aria-hidden="true">
          <div class="tufte-ref" style="left: ${cfg.refLine.val}%;">
            <span class="tufte-ref-label">${cfg.refLine.label}</span>
          </div>
        </div>
      ` : '';

      stage.innerHTML = `
        <div class="bench-head-row">
          <h3 class="bench-title">${cfg.title}</h3>
          <span class="bench-unit">${cfg.unit}</span>
        </div>
        <div class="bench-summary-strip">
          <div class="bench-big${cfg.bigTone === 'err' ? ' is-err' : ''}">${cfg.big}</div>
          <p class="bench-summary-copy">${cfg.summary}</p>
        </div>
        <div class="tufte-chart">
          <div class="tufte-grid" aria-hidden="true">
            <div class="tufte-tick" style="left:0%"><span>0%</span></div>
            <div class="tufte-tick" style="left:25%"><span>25%</span></div>
            <div class="tufte-tick" style="left:50%"><span>50%</span></div>
            <div class="tufte-tick" style="left:75%"><span>75%</span></div>
            <div class="tufte-tick" style="left:100%"><span>100%</span></div>
          </div>
          ${refHtml}
          <div class="tufte-rows">
            ${cfg.rows.map((r, i) => `
              <div class="tufte-row kind-${r.kind}${i === 0 ? ' is-focused' : ''}" data-row-idx="${i}" tabindex="0">
                <div class="tufte-label">
                  <span class="tufte-name">${r.name}</span>
                  <span class="tufte-sub">${r.sub}</span>
                </div>
                <div class="tufte-track"><div class="tufte-fill ${r.fill}" data-target-w="${r.val}"></div></div>
                <div class="tufte-val">${r.val.toFixed(2)}%</div>
              </div>
            `).join('')}
          </div>
        </div>
        <div class="bench-detail-strip" aria-live="polite">
          <span class="bench-detail-key" id="bench-detail-key">${cfg.rows[0].name} &mdash; ${cfg.rows[0].val.toFixed(2)}%</span>
          <span class="bench-detail-body" id="bench-detail-body">${cfg.rows[0].detail}</span>
        </div>
        <div class="bench-footnote">${cfg.footnote}</div>
      `;

      requestAnimationFrame(() => {
        stage.querySelectorAll('.tufte-fill[data-target-w]').forEach(fill => {
          fill.style.width = `${fill.dataset.targetW}%`;
        });
      });

      const rows = Array.from(stage.querySelectorAll('.tufte-row'));
      const detailKey = document.getElementById('bench-detail-key');
      const detailBody = document.getElementById('bench-detail-body');

      rows.forEach(rowEl => {
        const focusRow = () => {
          const r = cfg.rows[Number(rowEl.dataset.rowIdx)];
          rows.forEach(el => el.classList.toggle('is-focused', el === rowEl));
          if (detailKey) detailKey.textContent = `${r.name} — ${r.val.toFixed(2)}%`;
          if (detailBody) detailBody.textContent = r.detail;
        };
        rowEl.addEventListener('mouseenter', focusRow);
        rowEl.addEventListener('focus', focusRow);
        rowEl.addEventListener('click', focusRow);
      });
    }

    function setView(viewKey) {
      tabs.forEach(t => {
        const active = t.dataset.benchView === viewKey;
        t.classList.toggle('active', active);
        t.setAttribute('aria-selected', String(active));
      });
      if (viewKey === 'cot') renderCotView();
      else renderBarView(viewKey);
    }

    tabs.forEach(t => t.addEventListener('click', () => setView(t.dataset.benchView)));
    setView('libero');
  }

  /* ========================================================================
     15. SECTION 05 — PER-TASK FULL ROBODOJO COMPARISON EXPLORER (25 ACTIVE)
     ======================================================================== */
  function initDojoPerTask() {
    const host = document.getElementById('dojo-pertask-rows');
    const btns = Array.from(document.querySelectorAll('[data-dojo-sort]'));
    if (!host || !btns.length) return;

    function fmtPct(v) {
      return v > 0 ? `${v.toFixed(v % 1 === 0 ? 0 : 1)}%` : '0%';
    }

    function render(mode) {
      btns.forEach(b => {
        const act = b.dataset.dojoSort === mode;
        b.classList.toggle('active', act);
        b.setAttribute('aria-selected', String(act));
      });

      const list = DOJO_PERTASK.slice();
      if (mode === 'gain') {
        list.sort((a, b) => (b.rl - b.pear) - (a.rl - a.pear) || b.rl - a.rl);
      } else if (mode === 'pear') {
        list.sort((a, b) => b.pear - a.pear || b.rl - a.rl);
      } else {
        list.sort((a, b) => b.rl - a.rl || b.sft - a.sft || b.pear - a.pear);
      }

      const headerHtml = `
        <div class="pt-hdr">
          <span>Task (Held-Out Unseen Layouts)</span>
          <span>Success Rate Comparison (0&ndash;100%)</span>
          <div class="pt-hdr-vals">
            <span>FDPO</span>
            <span>Co-SFT</span>
            <span>PEAR</span>
          </div>
        </div>
      `;

      host.innerHTML = headerHtml + list.map(r => {
        const sparWin = r.rl >= r.pear && r.rl > 0;
        return `
          <div class="pt-row${sparWin ? ' is-spar-win' : ''}">
            <span class="pt-task" title="${r.task}">${r.task}</span>
            <div class="pt-bars">
              <div class="pt-bar-track"><div class="pt-bar-fill is-rl" style="width:${r.rl}%;"></div></div>
              <div class="pt-bar-track"><div class="pt-bar-fill is-sft" style="width:${r.sft}%;"></div></div>
              <div class="pt-bar-track"><div class="pt-bar-fill is-pear" style="width:${r.pear}%;"></div></div>
            </div>
            <div class="pt-vals">
              <span class="${r.rl > 0 ? 'pt-v-rl' : 'pt-v-zero'}">${fmtPct(r.rl)}</span>
              <span class="${r.sft > 0 ? 'pt-v-sft' : 'pt-v-zero'}">${fmtPct(r.sft)}</span>
              <span class="${r.pear > 0 ? 'pt-v-pear' : 'pt-v-zero'}">${fmtPct(r.pear)}</span>
            </div>
          </div>
        `;
      }).join('');
    }

    btns.forEach(b => b.addEventListener('click', () => render(b.dataset.dojoSort)));
    render('spar');
  }

  /* ========================================================================
     15B. SECTION 06 — 16-BENCHMARK VLM AUDIT & VLA COLLAPSE (SEALED TABLES)
          View 1: tab_vla_vlm_collapse.tex (4 Capability Groups across SOTA VLAs)
          View 2: tab6_vlm_retention.tex (All 16 Individual Benchmarks, 59,214)
     ======================================================================== */
  const VLM_COLLAPSE_GROUPS = [
    { id: 'base',       label: 'Untouched Base Vision-Language Model Anchors (Pre-VLA Checkpoints)' },
    { id: 'vla-libero', label: 'In-Domain Demonstration-Supervised VLAs (No VLM Co-Supervision)' },
    { id: 'vla-mot',    label: 'Industrial Pre-Trained & MoT Foundation VLAs (20K–100K+ Hours)' },
    { id: 'native',     label: 'Open-Weight Native Robot-Use Agents (Zero Action Head)' }
  ];

  const VLM_COLLAPSE_ROWS = [
    // Untouched Base VLM Anchors
    { group: 'base', kind: 'base', name: 'Qwen2.5-VL-3B Base', sub: 'Qwen2.5-VL-3B · Untouched Base VLM', text: 69.49, vision: 49.31, embodied: 44.17, pointing: 1.80, avg: 37.70, delta: 0.00 },
    { group: 'base', kind: 'base', name: 'Qwen3-VL-4B Base', sub: 'Qwen3-VL-4B · Untouched Base VLM', text: 73.62, vision: 86.34, embodied: 51.89, pointing: 67.84, avg: 65.05, delta: 0.00 },
    { group: 'base', kind: 'base', name: 'HY-Embodied-0.5 Base', sub: 'HunYuan-MoT-2B · Embodied Foundation VLM', text: 31.94, vision: 81.58, embodied: 49.02, pointing: 62.40, avg: 56.34, delta: 0.00 },

    // In-Domain Demonstration-Supervised VLAs
    { group: 'vla-libero', kind: 'vla', name: 'π₀.₅', sub: 'PaliGemma-3B + Exp. · Flow Expert (Non-AR Text)', text: null, vision: null, embodied: null, pointing: null, avg: null, delta: null, collapseText: 'Collapse‡' },
    { group: 'vla-libero', kind: 'vla', name: 'StarVLA-FAST', sub: 'Qwen2.5-VL-3B · Discrete FAST Action Tokens', text: 25.46, vision: 0.01, embodied: 1.15, pointing: 0.00, avg: 3.69, delta: -34.01 },
    { group: 'vla-libero', kind: 'vla', name: 'StarVLA-GR00T', sub: 'Qwen2.5-VL-3B · Flow-Matching DiT-B Head', text: 54.00, vision: 3.68, embodied: 21.69, pointing: 0.21, avg: 16.98, delta: -20.72 },
    { group: 'vla-libero', kind: 'vla', name: 'StarVLA-OFT', sub: 'Qwen3-VL-4B · Parallel MLP / L1 Regression', text: 48.89, vision: 17.16, embodied: 12.99, pointing: 0.15, avg: 15.05, delta: -50.00 },
    { group: 'vla-libero', kind: 'vla', name: 'ABot-M0', sub: 'Qwen3-VL-4B · Diffusion Action Manifold DiT', text: 24.23, vision: 0.00, embodied: 4.24, pointing: 0.00, avg: 4.89, delta: -60.16 },

    // Industrial Pre-Trained & MoT Foundation VLAs (20K-100K+ hrs)
    { group: 'vla-mot', kind: 'vla', name: 'Xiaomi-Robotics-0 (Pretrain)', sub: 'Qwen3-VL-4B · Stage-1 Pretrain + 16L Flow DiT', text: 54.22, vision: 73.83, embodied: 43.16, pointing: 17.73, avg: 43.94, delta: -21.11 },
    { group: 'vla-mot', kind: 'vla', name: 'Xiaomi-Robotics-0 (LIBERO)', sub: 'Qwen3-VL-4B · + Stage-2 LIBERO Fine-Tuning', text: 25.30, vision: 0.00, embodied: 0.00, pointing: 0.00, avg: 3.16, delta: -61.89 },
    { group: 'vla-mot', kind: 'vla', name: 'Xiaomi-Robotics-1 (XR-1)', sub: 'Qwen3-VL-4B MoT · 100K+h UMI Pretrain (5B MoT)', text: 24.73, vision: 67.78, embodied: 33.97, pointing: 5.24, avg: 31.97, delta: -33.08 },
    { group: 'vla-mot', kind: 'vla', name: 'LingBot-VLA-4B (v1)', sub: 'Qwen2.5-VL-3B · 20Kh 9-Robot Bimanual Flow', text: 24.34, vision: 0.00, embodied: 1.50, pointing: 0.00, avg: 3.70, delta: -34.00 },
    { group: 'vla-mot', kind: 'vla', name: 'LingBot-VLA-v2-6B', sub: 'Qwen3-VL-4B · 60Kh Pretrain + Depth Distill', text: 23.92, vision: 0.00, embodied: 0.00, pointing: 0.00, avg: 2.99, delta: -62.06 },
    { group: 'vla-mot', kind: 'vla', name: 'HY-VLA-0.5 (UMI)', sub: 'HunYuan-MoT-2B · MoT Embodied VLA Post-Train', text: 24.85, vision: 0.00, embodied: 2.21, pointing: 0.00, avg: 4.07, avgNote: '†', delta: -52.27 },

    // Open-Weight Native Robot-Use Agents
    { group: 'native', kind: 'native', name: 'Qwen3.8-27B-PEAR', sub: 'Qwen3.8-27B · RL-Only (No CPT, No SFT)', text: 79.78, vision: 90.49, embodied: 55.03, pointing: 75.22, avg: 69.82, delta: -0.85 },
    { group: 'native', kind: 'base', name: 'Qwen3.5-9B Base', sub: 'Qwen3.5-9B · Untrained Base VLM', text: 74.62, vision: 87.96, embodied: 56.22, pointing: 70.98, avg: 68.16, delta: 0.00 },
    { group: 'native', kind: 'ours', name: 'SPAR-9B Co-SFT (Ours)', sub: 'Qwen3.5-9B · ~45B Joint CPT + VLM Co-SFT', text: 78.97, vision: 88.93, embodied: 61.86, pointing: 77.90, avg: 73.09, delta: 4.93 },
    { group: 'native', kind: 'ours', name: 'SPAR-9B RL Fast (Ours)', sub: 'Qwen3.5-9B · Full Pipeline + RL (0-CoT)', text: 78.95, vision: 88.73, embodied: 61.74, pointing: 77.94, avg: 73.00, delta: 4.84 },
    { group: 'native', kind: 'ours-top', name: 'SPAR-9B RL Think (Ours)', sub: 'Qwen3.5-9B · Full Pipeline + Multi-Turn RL', text: 78.98, vision: 88.67, embodied: 62.06, pointing: 78.38, avg: 73.25, delta: 5.09 }
  ];

  const VLM_16BMK_GROUPS = [
    { id: 'all',      label: 'All 16 Benchmarks',           short: 'ALL',   count: 16 },
    { id: 'text',     label: 'Text Reasoning (2)',          short: 'TEXT',  count: 2 },
    { id: 'vision',   label: 'Visual Perception (3)',       short: 'VIS',   count: 3 },
    { id: 'embodied', label: 'Embodied Spatial & Physics (7)', short: 'EMB', count: 7 },
    { id: 'pointing', label: '2D Pointing & Affordance (4)', short: '2D PT', count: 4 }
  ];

  const VLM_16BMK_ROWS = [
    // General Text (2)
    { group: 'text', grpTag: 'TEXT', name: 'MMLU',         samples: 14042, base: 70.23, act: 74.59, sft8: 77.30, cosft: 77.77, fast: 77.72, think: 77.77, delta:  7.54 },
    { group: 'text', grpTag: 'TEXT', name: 'CMMLU',        samples: 11582, base: 79.01, act: 80.30, sft8: 80.16, cosft: 80.17, fast: 80.17, think: 80.18, delta:  1.17 },
    // Visual Perception (3)
    { group: 'vision', grpTag: 'VIS', name: 'CV-Bench',     samples:  2638, base: 87.19, act: 73.62, sft8: 86.35, cosft: 88.25, fast: 88.10, think: 88.21, delta:  1.02 },
    { group: 'vision', grpTag: 'VIS', name: 'CountBenchQA', samples:   491, base: 88.39, act: 71.69, sft8: 89.00, cosft: 90.22, fast: 89.61, think: 89.41, delta:  1.02 },
    { group: 'vision', grpTag: 'VIS', name: 'RefCOCOg',     samples:  9602, base: 88.29, act: 80.52, sft8: 86.59, cosft: 88.33, fast: 88.47, think: 88.38, delta:  0.09 },
    // Embodied Spatial & Physics (7)
    { group: 'embodied', grpTag: 'EMB', name: 'EmbSpatial',  samples:  3640, base: 77.58, act: 69.56, sft8: 76.24, cosft: 80.30, fast: 80.16, think: 80.36, delta:  2.78 },
    { group: 'embodied', grpTag: 'EMB', name: 'RoboSpatial', samples:   350, base: 66.03, act: 57.43, sft8: 65.14, cosft: 64.86, fast: 64.57, think: 64.86, delta: -1.17 },
    { group: 'embodied', grpTag: 'EMB', name: 'Cosmos',      samples:   510, base: 63.92, act: 53.73, sft8: 70.20, cosft: 73.53, fast: 72.94, think: 73.53, delta:  9.61 },
    { group: 'embodied', grpTag: 'EMB', name: 'PhysBench',   samples: 10002, base: 55.09, act: 52.33, sft8: 57.36, cosft: 58.19, fast: 58.26, think: 58.41, delta:  3.32 },
    { group: 'embodied', grpTag: 'EMB', name: 'RoboVQA',     samples:  1921, base: 46.59, act: 41.57, sft8: 56.79, cosft: 58.43, fast: 58.52, think: 58.36, delta: 11.77 },
    { group: 'embodied', grpTag: 'EMB', name: 'ERQA',        samples:   400, base: 46.00, act: 42.25, sft8: 51.50, cosft: 50.50, fast: 50.75, think: 52.00, delta:  6.00 },
    { group: 'embodied', grpTag: 'EMB', name: 'EgoPlan2',    samples:  1321, base: 38.30, act: 29.83, sft8: 46.63, cosft: 47.24, fast: 47.01, think: 46.93, delta:  8.63 },
    // 2D Pointing & Affordance (4)
    { group: 'pointing', grpTag: '2D PT', name: 'RoboRefIt',   samples: 2000, base: 86.42, act: 21.55, actDrop: '−64.9', sft8: 85.80, cosft: 87.70, fast: 88.00, think: 88.15, delta:  1.73 },
    { group: 'pointing', grpTag: '2D PT', name: 'RoboAfford',  samples:  338, base: 72.52, act: 39.79, actDrop: '−32.7', sft8: 80.77, cosft: 81.89, fast: 81.77, think: 82.88, delta: 10.36 },
    { group: 'pointing', grpTag: '2D PT', name: 'Where2Place', samples:  100, base: 66.00, act: 32.00, actDrop: '−34.0', sft8: 76.00, cosft: 80.00, fast: 80.00, think: 82.00, delta: 16.00 },
    { group: 'pointing', grpTag: '2D PT', name: 'RefSpatial',  samples:  277, base: 59.00, act: 13.00, actDrop: '−46.0', sft8: 59.00, cosft: 62.00, fast: 62.00, think: 60.50, delta:  1.50 }
  ];

  function initVlmAudit() {
    const viewTabs = Array.from(document.querySelectorAll('[data-vlm-view]'));
    const stage = document.getElementById('vlm-audit-stage');
    if (!viewTabs.length || !stage) return;

    let activeView = 'collapse';
    let sortKey = 'grouped'; // 'grouped' | 'text' | 'vision' | 'embodied' | 'pointing' | 'avg' | 'delta'
    let sortDir = 'desc';
    let activeGroup = 'all';

    function fmtNum(v) {
      return v === null || v === undefined ? '—' : v.toFixed(2);
    }

    function fmtSignedDelta(v) {
      if (v === null || v === undefined) return 'Collapse';
      if (Math.abs(v) < 0.005) return '0.00';
      return (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2);
    }

    function renderMetricCell(val, row, isAvgCol) {
      if (val === null || val === undefined) {
        if (isAvgCol && row.collapseText) {
          return `<span class="vlm-val is-err">${row.collapseText}</span>`;
        }
        return `<span class="vlm-val is-muted">&mdash;</span>`;
      }
      const isOursTop = row.kind === 'ours-top';
      const isOurs = row.kind === 'ours' || isOursTop;
      const isCollapse = row.kind === 'vla' && val < 10.0;
      const isSoftCollapse = row.kind === 'vla' && isAvgCol && val < 20.0;
      const errCell = isCollapse || isSoftCollapse;

      let valCls = '';
      if (errCell) valCls = ' is-err';
      else if (isOursTop || (isOurs && isAvgCol)) valCls = ' is-strong';

      let fillCls = '';
      if (errCell) fillCls = ' is-err';
      else if (isOursTop) fillCls = ' is-ours';
      else if (isOurs) fillCls = ' is-ours-mid';

      const w = Math.max(val > 0 ? 2 : 0, Math.min(100, val));
      const suffix = isAvgCol && row.avgNote ? row.avgNote : '';
      return `
        <div class="vlm-cell-stack">
          <span class="vlm-val${valCls}">${val.toFixed(2)}${suffix}</span>
          <span class="vlm-mbar" aria-hidden="true"><span class="vlm-mbar-fill${fillCls}" style="width:${w.toFixed(1)}%;display:block;"></span></span>
        </div>
      `;
    }

    function renderDeltaCell(row) {
      if (row.delta === null || row.delta === undefined) {
        return `<span class="vlm-delta-val is-err">Collapse</span>`;
      }
      let cls = 'is-zero';
      if (row.delta > 0.5) cls = 'is-pos';
      else if (row.delta <= -15.0) cls = 'is-err';
      else if (row.delta < -0.005) cls = 'is-minor-neg';
      else if (row.delta > 0.005) cls = 'is-minor-neg';
      return `<span class="vlm-delta-val ${cls}">${fmtSignedDelta(row.delta)}</span>`;
    }

    function renderCollapseRow(r) {
      const trCls = r.kind === 'ours-top'
        ? ' class="is-ours is-ours-top"'
        : (r.kind === 'ours' ? ' class="is-ours"' : '');
      return `
        <tr${trCls}>
          <td>
            <span class="vlm-model-name" title="${r.name}">${r.name}</span>
            <span class="vlm-model-sub" title="${r.sub}">${r.sub}</span>
          </td>
          <td>${renderMetricCell(r.text, r, false)}</td>
          <td>${renderMetricCell(r.vision, r, false)}</td>
          <td>${renderMetricCell(r.embodied, r, false)}</td>
          <td>${renderMetricCell(r.pointing, r, false)}</td>
          <td class="is-hi-col">${renderMetricCell(r.avg, r, true)}</td>
          <td>${renderDeltaCell(r)}</td>
        </tr>
      `;
    }

    function renderCollapseView() {
      const cols = [
        { key: 'text',     label: 'Text<br>(2)' },
        { key: 'vision',   label: 'Vision<br>(3)' },
        { key: 'embodied', label: 'Embodied<br>(7)' },
        { key: 'pointing', label: '2D Point.<br>(4)' },
        { key: 'avg',      label: '16-Bmk<br>Avg (%)', hi: true },
        { key: 'delta',    label: '&Delta; vs.<br>Base' }
      ];

      let tbodyHtml = '';
      if (sortKey === 'grouped') {
        VLM_COLLAPSE_GROUPS.forEach(g => {
          tbodyHtml += `<tr class="vlm-group-row"><td colspan="7">${g.label}</td></tr>`;
          VLM_COLLAPSE_ROWS.filter(r => r.group === g.id).forEach(r => {
            tbodyHtml += renderCollapseRow(r);
          });
        });
      } else {
        const sorted = VLM_COLLAPSE_ROWS.slice().sort((a, b) => {
          const av = a[sortKey];
          const bv = b[sortKey];
          if (av === null && bv === null) return 0;
          if (av === null) return 1;
          if (bv === null) return -1;
          return sortDir === 'desc' ? bv - av : av - bv;
        });
        tbodyHtml = sorted.map(renderCollapseRow).join('');
      }

      const sortPills = [
        { id: 'grouped',  label: 'Grouped' },
        { id: 'avg',      label: 'Sort: 16-Bmk Avg' },
        { id: 'pointing', label: 'Sort: 2D Pointing' },
        { id: 'delta',    label: 'Sort: Δ vs. Base' }
      ];

      stage.innerHTML = `
        <div class="vlm-toolbar">
          <div class="mini-tabs" role="tablist" aria-label="VLA collapse sort order">
            ${sortPills.map(p => `
              <button class="mini-tab${sortKey === p.id ? ' active' : ''}" type="button" data-vlm-sort="${p.id}">
                ${p.label}${sortKey === p.id && p.id !== 'grouped' ? (sortDir === 'desc' ? ' ↓' : ' ↑') : ''}
              </button>
            `).join('')}
          </div>
          <span class="vlm-toolbar-note">19 checkpoints &middot; 59,214 samples &middot; Click any metric header to sort</span>
        </div>

        <div class="vlm-table-wrap">
          <table class="vlm-table vlm-collapse-tbl" aria-label="SOTA VLA catastrophic forgetting across 4 VLM capability groups">
            <colgroup>
              <col class="col-model">
              <col class="col-grp">
              <col class="col-grp">
              <col class="col-grp">
              <col class="col-grp">
              <col class="col-avg">
              <col class="col-delta">
            </colgroup>
            <thead>
              <tr>
                <th>Model &middot; Backbone / Regime</th>
                ${cols.map(c => {
                  const isS = sortKey === c.key;
                  const arrow = isS ? `<span class="vlm-sort-arrow">${sortDir === 'desc' ? '↓' : '↑'}</span>` : '';
                  return `
                    <th class="${c.hi ? 'is-hi-col' : ''}">
                      <button class="vlm-sort-btn${isS ? ' is-sorted' : ''}" type="button" data-vlm-col="${c.key}" title="Sort by ${c.key}">
                        <span>${c.label}</span>${arrow}
                      </button>
                    </th>
                  `;
                }).join('')}
              </tr>
            </thead>
            <tbody>${tbodyHtml}</tbody>
          </table>
        </div>

        <div class="vlm-plate-foot">
          &Delta; vs. Base compares each model against its untouched base VLM (Qwen2.5-VL-3B, Qwen3-VL-4B, HY-Embodied-0.5, Qwen3.8-27B, or Qwen3.5-9B). Values &lt;10% on VLA/MoT policies and severe &Delta; drops are highlighted in brick. &dagger;&thinsp;HY-VLA-0.5: 15/16 sealed + 9,000/10,002 PhysBench (58,212/59,214 samples). &ddagger;&thinsp;&pi;<sub>0.5</sub> cannot emit open-ended autoregressive text under the 16-benchmark protocol.
        </div>
      `;

      stage.querySelectorAll('[data-vlm-sort]').forEach(btn => {
        btn.addEventListener('click', () => {
          const k = btn.dataset.vlmSort;
          if (k === 'grouped') {
            sortKey = 'grouped';
            sortDir = 'desc';
          } else if (sortKey === k) {
            sortDir = sortDir === 'desc' ? 'asc' : 'desc';
          } else {
            sortKey = k;
            sortDir = 'desc';
          }
          renderCollapseView();
        });
      });

      stage.querySelectorAll('[data-vlm-col]').forEach(btn => {
        btn.addEventListener('click', () => {
          const k = btn.dataset.vlmCol;
          if (sortKey === k) sortDir = sortDir === 'desc' ? 'asc' : 'desc';
          else { sortKey = k; sortDir = 'desc'; }
          renderCollapseView();
        });
      });
    }

    function render16BmkView() {
      const filtered = activeGroup === 'all'
        ? VLM_16BMK_ROWS
        : VLM_16BMK_ROWS.filter(r => r.group === activeGroup);

      const totalSamples = filtered.reduce((s, r) => s + r.samples, 0);
      const avgOf = fn => filtered.reduce((s, r) => s + fn(r), 0) / filtered.length;

      // Use exact sealed macro averages for full 16-benchmark view, exact group means when filtered
      const sumBase  = activeGroup === 'all' ? 68.16 : avgOf(r => r.base);
      const sumAct   = activeGroup === 'all' ? 52.11 : avgOf(r => r.act);
      const sumCosft = activeGroup === 'all' ? 73.09 : avgOf(r => r.cosft);
      const sumFast  = activeGroup === 'all' ? 73.00 : avgOf(r => r.fast);
      const sumThink = activeGroup === 'all' ? 73.25 : avgOf(r => r.think);
      const sumDelta = activeGroup === 'all' ?  5.09 : (sumThink - sumBase);
      const actDiff  = sumAct - sumBase;
      const winsCount = filtered.filter(r => r.think > r.base).length;

      const summaryLabel = activeGroup === 'all'
        ? '16-Benchmark Macro Average'
        : `${VLM_16BMK_GROUPS.find(g => g.id === activeGroup).label} Mean`;

      const rowsHtml = filtered.map(r => {
        const isActCollapse = (r.act - r.base) <= -15.0;
        const deltaCls = r.delta > 0 ? 'is-pos' : 'is-minor-neg';
        const thinkW = Math.max(2, Math.min(100, r.think));
        return `
          <tr>
            <td>
              <span class="vlm-model-name">${r.name}</span>
              <span class="vlm-bmk-meta">
                ${activeGroup === 'all' ? `<span class="vlm-grp-chip">${r.grpTag}</span>` : ''}
                <span>n=${r.samples.toLocaleString()}</span>
              </span>
            </td>
            <td><span class="vlm-val${r.base > r.think ? ' is-strong' : ''}">${r.base.toFixed(2)}</span></td>
            <td>
              <span class="vlm-val${isActCollapse ? ' is-err' : ''}">${r.act.toFixed(2)}</span>${r.actDrop ? `<span class="vlm-drop-tag">(${r.actDrop})</span>` : ''}
            </td>
            <td><span class="vlm-val">${r.cosft.toFixed(2)}</span></td>
            <td><span class="vlm-val">${r.fast.toFixed(2)}</span></td>
            <td class="is-hi-col">
              <div class="vlm-cell-stack">
                <span class="vlm-val is-strong">${r.think.toFixed(2)}</span>
                <span class="vlm-mbar" aria-hidden="true"><span class="vlm-mbar-fill is-ours" style="width:${thinkW.toFixed(1)}%;display:block;"></span></span>
              </div>
            </td>
            <td><span class="vlm-delta-val ${deltaCls}">${fmtSignedDelta(r.delta)}</span></td>
          </tr>
        `;
      }).join('');

      const actSummaryDrop = activeGroup === 'all'
        ? '−16.1'
        : `${actDiff >= 0 ? '+' : '−'}${Math.abs(actDiff).toFixed(1)}`;

      stage.innerHTML = `
        <div class="vlm-kpi-strip" aria-label="16-benchmark retention headline comparison">
          <div class="vlm-kpi">
            <div class="vlm-kpi-v">68.16%</div>
            <div class="vlm-kpi-k">Qwen3.5-9B Base</div>
            <div class="vlm-kpi-s">Unmodified reference VLM</div>
          </div>
          <div class="vlm-kpi">
            <div class="vlm-kpi-v is-err">52.11%</div>
            <div class="vlm-kpi-k">Action-Only (0% VLM)</div>
            <div class="vlm-kpi-s is-err">&minus;44.4 pp 2D pointing collapse</div>
          </div>
          <div class="vlm-kpi">
            <div class="vlm-kpi-v">73.09%</div>
            <div class="vlm-kpi-k">SPAR-9B Co-SFT</div>
            <div class="vlm-kpi-s">+4.93 pp pre-RL (8&ndash;16% VLM)</div>
          </div>
          <div class="vlm-kpi is-ours">
            <div class="vlm-kpi-v">73.25%</div>
            <div class="vlm-kpi-k">SPAR-9B RL Think</div>
            <div class="vlm-kpi-s">+5.09 pp &middot; 15/16 wins &middot; 0% leak</div>
          </div>
        </div>

        <div class="vlm-toolbar">
          <div class="mini-tabs" role="tablist" aria-label="Capability group filter">
            ${VLM_16BMK_GROUPS.map(g => `
              <button class="mini-tab${activeGroup === g.id ? ' active' : ''}" role="tab" aria-selected="${activeGroup === g.id}" type="button" data-vlm-group="${g.id}">
                ${g.label}
              </button>
            `).join('')}
          </div>
          <span class="vlm-toolbar-note">${filtered.length} bmks &middot; ${totalSamples.toLocaleString()} samples &middot; wins ${winsCount}/${filtered.length}</span>
        </div>

        <div class="vlm-table-wrap">
          <table class="vlm-table vlm-16bmk-tbl" aria-label="Per-benchmark breakdown across 16 multimodal and embodied evaluations">
            <colgroup>
              <col class="col-bmk">
              <col class="col-base">
              <col class="col-act">
              <col class="col-sft">
              <col class="col-fast">
              <col class="col-think">
              <col class="col-delta">
            </colgroup>
            <thead>
              <tr>
                <th>Benchmark &middot; Samples</th>
                <th>Qwen3.5<br>Base</th>
                <th>Action-Only<br>(0% VLM)</th>
                <th>SPAR-9B<br>Co-SFT</th>
                <th>SPAR-9B<br>RL Fast</th>
                <th class="is-hi-col">SPAR-9B<br>RL Think</th>
                <th>&Delta; vs.<br>Base</th>
              </tr>
            </thead>
            <tbody>
              ${rowsHtml}
              <tr class="is-summary-row">
                <td>
                  <span class="vlm-model-name">${summaryLabel}</span>
                  <span class="vlm-bmk-meta"><span>n=${totalSamples.toLocaleString()}</span></span>
                </td>
                <td>${sumBase.toFixed(2)}</td>
                <td>
                  <span class="vlm-val${actDiff <= -10 ? ' is-err' : ''}">${sumAct.toFixed(2)}</span><span class="vlm-drop-tag" style="${actDiff > -5 ? 'color:var(--ink-muted);' : ''}">(${actSummaryDrop})</span>
                </td>
                <td>${sumCosft.toFixed(2)}</td>
                <td>${sumFast.toFixed(2)}</td>
                <td class="is-hi-col"><strong>${sumThink.toFixed(2)}</strong></td>
                <td><span class="vlm-delta-val ${sumDelta >= 0 ? 'is-pos' : 'is-minor-neg'}">${fmtSignedDelta(sumDelta)}</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="vlm-plate-foot">
          &Delta; vs. Base reports percentage-point gain of SPAR-9B RL (Think, 73.25%, +5.09 pp) over unmodified Qwen3.5-9B Base (68.16%). SPAR-9B RL Fast (0-CoT) reaches 73.00% (+4.84 pp) and SPAR-9B Co-SFT reaches 73.09% (+4.93 pp), all with 0.0% JSON action leakage across all 59,214 evaluation samples.
        </div>
      `;

      stage.querySelectorAll('[data-vlm-group]').forEach(btn => {
        btn.addEventListener('click', () => {
          activeGroup = btn.dataset.vlmGroup;
          render16BmkView();
        });
      });
    }

    function setView(v) {
      activeView = v;
      viewTabs.forEach(t => {
        const act = t.dataset.vlmView === v;
        t.classList.toggle('active', act);
        t.setAttribute('aria-selected', String(act));
      });
      if (v === 'collapse') renderCollapseView();
      else render16BmkView();
    }

    viewTabs.forEach(t => t.addEventListener('click', () => setView(t.dataset.vlmView)));
    setView('collapse');
  }

  /* ========================================================================
     16. SECTION 07 — EDGE ENGINE WATERFALL SWITCHER (9B / 27B)
     ======================================================================== */
  function initEdgeWaterfall() {
    const btns = Array.from(document.querySelectorAll('[data-edge-scale]'));
    const wfHost = document.getElementById('edge-waterfall');
    const hlHost = document.getElementById('edge-highlights');
    const titleEl = document.getElementById('edge-wf-title');
    const subEl = document.getElementById('edge-wf-sub');
    if (!btns.length || !wfHost) return;

    function render(scale) {
      const cfg = EDGE_SCALES[scale] || EDGE_SCALES['9b'];
      btns.forEach(b => {
        const act = b.dataset.edgeScale === scale;
        b.classList.toggle('active', act);
        b.setAttribute('aria-selected', String(act));
      });

      if (titleEl) titleEl.textContent = cfg.title;
      if (subEl) subEl.textContent = cfg.sub;

      wfHost.innerHTML = cfg.steps.map(s => {
        const pct = Math.max(5, (s.ms / cfg.maxMs) * 100);
        const cls = s.state === 'final' ? ' is-final' : (s.state === 'step' ? ' is-step' : '');
        return `
          <div class="wf-row${cls}">
            <div>
              <span class="wf-name">${s.name}</span>
              <span class="wf-hw">${s.hw}</span>
            </div>
            <div class="wf-track">
              <div class="wf-fill" style="width: 0%;" data-w="${pct.toFixed(1)}"></div>
            </div>
            <div class="wf-val">
              <span class="wf-ms">${s.ms.toFixed(1)} ms</span>
              <span class="wf-speed">${s.speed}</span>
            </div>
          </div>
        `;
      }).join('');

      if (hlHost) {
        hlHost.innerHTML = cfg.highlights.map(h => `
          <div class="edge-kpi-cell">
            <div class="edge-kpi-v">${h.val}</div>
            <div class="edge-kpi-k">${h.key}</div>
          </div>
        `).join('');
      }

      requestAnimationFrame(() => {
        wfHost.querySelectorAll('.wf-fill[data-w]').forEach(el => {
          el.style.width = `${el.dataset.w}%`;
        });
      });
    }

    btns.forEach(b => b.addEventListener('click', () => render(b.dataset.edgeScale)));
    render('9b');
  }

  /* ========================================================================
     10B. SECTION 03.0 — ANIMATED 3-STAGE FULL-LIFECYCLE PIPELINE (CPT -> SFT -> RL)
     ======================================================================== */
  function initMethodLifecycle() {
    const svgHost = document.getElementById('lc-svg-host');
    const summaryHost = document.getElementById('lc-summary-grid');
    const footCap = document.getElementById('lc-foot-caption');
    const jumpLink = document.getElementById('lc-jump-link');
    const progFill = document.getElementById('lc-progress-fill');
    const playBtn = document.getElementById('lc-play-btn');
    const nextBtn = document.getElementById('lc-next-btn');
    const tabs = Array.from(document.querySelectorAll('.mplate-tab[data-lc-stage]'));

    if (!svgHost || !summaryHost || !tabs.length) return;

    const ORDER = ['cpt', 'sft', 'rl'];
    const STAGE_MS = 5200;
    const GOLD = '#C98A00';
    const GOLD_SOFT = '#FDF7E7';

    const STAGES = {
      cpt: {
        idx: 0,
        jumpHref: '#method-cpt',
        jumpLabel: 'Deep-dive 3.2 CPT ↓',
        foot: 'Stage 1 embeds 3D hand–eye geometry & spatial physics directly into VLM weights before any task-specific SFT or RL.',
        cards: [
          {
            k: '01 · WHAT GOES IN',
            v: '<strong>~500K real trajectories</strong> (7 platforms, 4 CPT objectives) step-stratified with <strong>65% general &amp; embodied VLM</strong> streams in 16K BFD packs.'
          },
          {
            k: '02 · WHAT IT DOES',
            v: 'Trains with <strong>&eta;<sub>ViT</sub> = 0.25 &eta;<sub>LLM</sub></strong>, sub-doc <code>cu_seqlens</code> isolation, and two-stage broad &rarr; dual-arm kinematic annealing.'
          },
          {
            k: '03 · WHAT UNLOCKS',
            v: 'Turns a cold VLM into an embodied backbone: raw VLM jumps <strong>68.16% &rarr; 71.93%</strong> while downstream RoboDojo-2 climbs <strong>+14.6 pp</strong>.'
          }
        ]
      },
      sft: {
        idx: 1,
        jumpHref: '#method-sft',
        jumpLabel: 'Deep-dive 3.3 Co-SFT ↓',
        foot: 'Stage 2 aligns closed-loop execution across 7 manipulation suites without slicing long horizons or forgetting VLM intelligence.',
        cards: [
          {
            k: '01 · WHAT GOES IN',
            v: '<strong>~550K replay-verified episodes</strong> across 7 sim suites (84&ndash;92%) co-trained with <strong>8&ndash;16% targeted VLM anchors</strong> (pointing, spatial, OCR, text).'
          },
          {
            k: '02 · WHAT IT DOES',
            v: 'Drops failed replays, masks contact-jammed turns (<code>loss_mask=0</code>), and trains untruncated <strong>278K episodes</strong> (8-way Ulysses SP) in Think + 0-CoT modes.'
          },
          {
            k: '03 · WHAT UNLOCKS',
            v: 'Launches zero-RL closed-loop mastery: <strong>90.75%</strong> 0-CoT / <strong>94.05%</strong> Think on LIBERO-2000, <strong>73.95%</strong> OOD Pro, and <strong>73.09%</strong> 16-Bmk VLM.'
          }
        ]
      },
      rl: {
        idx: 2,
        jumpHref: '#method-fdpo',
        jumpLabel: 'Deep-dive 3.4 FDPO RL ↓',
        foot: 'Stage 3 closes the sim-to-execution gap under live physics, internalizing System-2 deliberation into reflexive zero-CoT control.',
        cards: [
          {
            k: '01 · WHAT GOES IN',
            v: 'Asynchronous groups of <strong>G = 8</strong> live closed-loop rollouts in parallel MuJoCo / Isaac Sim environments — with <strong>0% VLM replay</strong>.'
          },
          {
            k: '02 · WHAT IT DOES',
            v: 'Assigns oscillation-proof <strong>monotone frontier credit</strong> (<code>&gamma;=0.94</code>), trajectory-balanced normalization (<strong>TB-Norm</strong>), <strong>SCAH</strong> early stopping, and KL anchoring.'
          },
          {
            k: '03 · WHAT UNLOCKS',
            v: 'Pushes 0-CoT LIBERO to <strong>99.55%</strong>, OOD Pro to <strong>80.25%</strong>, Full RoboDojo to <strong>12.27% (24/54)</strong>, while holding <strong>73.25% (+5.09 pp)</strong> VLM.'
          }
        ]
      }
    };

    let activeKey = 'cpt';
    let playing = true;
    let elapsed = 0;
    let lastTs = performance.now();

    function renderWorkbench(key, pal) {
      if (key === 'cpt') {
        return `
          <!-- Panel 1: 16K BFD Pack Stream -->
          <rect x="12" y="108" width="214" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
          <text x="22" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">INPUT · 16K BFD PACK STREAM</text>

          <!-- Animated incoming 35% robot / 65% VLM blocks -->
          <rect x="22" y="136" width="194" height="22" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
          <rect class="lc-grow" x="23" y="137" width="66" height="20" fill="${pal.ink}"/>
          <text x="56" y="150" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="500" fill="#FFFFFF">35% Robot</text>
          <line x1="89" y1="137" x2="89" y2="157" stroke="${GOLD}" stroke-width="1.6"/>
          <rect class="lc-grow" x="90" y="137" width="122" height="20" fill="#E6E6E6"/>
          <text x="151" y="150" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.ink}">65% VLM Co-Train</text>

          <!-- 4 CPT task chips -->
          <rect x="22" y="167" width="94" height="19" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
          <text x="69" y="179" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">T1 Multi-Turn</text>
          <rect x="122" y="167" width="94" height="19" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
          <text x="169" y="179" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">T2 Visual IDM</text>
          <rect x="22" y="191" width="94" height="19" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
          <text x="69" y="203" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">T3 Waypoints</text>
          <rect x="122" y="191" width="94" height="19" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
          <text x="169" y="203" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">T4 2D-3D Pose</text>

          <text x="22" y="226" font-family="JetBrains Mono, monospace" font-size="7.1" fill="${pal.muted}">cu_seqlens isolated · 98.4% fill</text>
          <text x="22" y="239" font-family="JetBrains Mono, monospace" font-size="7.1" fill="${pal.ink}">~500K real trajs · 7 hardware platforms</text>

          <!-- Arrow 1->2 -->
          <line x1="226" y1="179" x2="246" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
          <polygon points="245,175.8 251,179 245,182.2" fill="${GOLD}"/>

          <!-- Panel 2: Weight Adaptation Mechanism -->
          <rect x="252" y="108" width="218" height="142" rx="2" fill="${pal.bg}" stroke="${pal.ink}" stroke-width="1.2"/>
          <text x="262" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.ink}">INSIDE STAGE 1 · WEIGHT ADAPTATION</text>

          <!-- ViT protected block -->
          <rect x="264" y="136" width="84" height="44" rx="2" fill="${pal.inset}" stroke="${pal.ruleMid}"/>
          <text x="306" y="153" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.8" font-weight="500" fill="${pal.ink}">27L ViT</text>
          <text x="306" y="166" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.9" fill="${pal.muted}">η = 0.25× LLM</text>
          <text x="306" y="176" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.4" fill="${GOLD}">Preserved</text>

          <!-- Animated flow ViT -> LLM -->
          <line x1="348" y1="158" x2="365" y2="158" stroke="${GOLD}" stroke-width="1.4" class="lc-flow-active"/>
          <polygon points="364,155.3 369,158 364,160.7" fill="${GOLD}"/>

          <!-- LLM Hybrid Backbone -->
          <rect x="370" y="136" width="88" height="44" rx="2" fill="${GOLD_SOFT}" stroke="${GOLD}" stroke-width="1.2"/>
          <text x="414" y="153" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.8" font-weight="600" fill="${pal.ink}">32L Hybrid</text>
          <text x="414" y="166" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.body}">1.0× LR · FP32</text>
          <text x="414" y="176" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.4" fill="${pal.muted}">DeltaNet + Attn</text>

          <!-- Two-stage curriculum bar -->
          <rect x="264" y="191" width="194" height="24" rx="1.5" fill="${pal.inset}" stroke="${pal.rule}"/>
          <rect class="lc-grow" x="265" y="192" width="114" height="22" fill="#ECECEC"/>
          <text x="322" y="206" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">S1 Broad (~26–31B)</text>
          <rect class="lc-grow" x="380" y="192" width="77" height="22" fill="${pal.ink}"/>
          <text x="418" y="206" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" font-weight="500" fill="#FFFFFF">S2 Dual-Arm</text>

          <text x="264" y="232" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">Zero action heads · native JSON tokens</text>
          <circle class="lc-pulse" cx="452" cy="229" r="3" fill="${GOLD}"/>

          <!-- Arrow 2->3 -->
          <line x1="470" y1="179" x2="490" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
          <polygon points="489,175.8 495,179 489,182.2" fill="${GOLD}"/>

          <!-- Panel 3: Stage 1 Capability Gain -->
          <rect x="496" y="108" width="212" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
          <text x="506" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">OUTPUT · EMBODIED BACKBONE</text>

          <text x="506" y="144" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">16-Bmk Raw VLM</text>
          <text x="698" y="144" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="600" fill="${pal.ink}">68.16 → 71.93%</text>
          <rect x="506" y="149" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect x="506" y="149" width="131" height="6" rx="1" fill="${pal.stone}"/>
          <rect class="lc-grow" x="637" y="149" width="14" height="6" rx="1" fill="${GOLD}"/>

          <text x="506" y="175" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">Dual-Arm RoboDojo-2 Prior</text>
          <text x="698" y="175" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="600" fill="${GOLD}">+14.63 pp</text>
          <rect x="506" y="180" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect class="lc-grow" x="506" y="180" width="142" height="6" rx="1" fill="${pal.ink}"/>

          <text x="506" y="206" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">3D Geometry &amp; Kinematic Prior</text>
          <text x="698" y="206" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" font-weight="500" fill="${pal.ink}">Grounded</text>
          <rect x="506" y="211" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect class="lc-grow" x="506" y="211" width="166" height="6" rx="1" fill="${pal.ink}"/>

          <text x="506" y="238" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">Checkpoint: SPAR-9B-CPT</text>
        `;
      }

      if (key === 'sft') {
        return `
          <!-- Panel 1: Physics Replay Verification Gate -->
          <rect x="12" y="108" width="214" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
          <text x="22" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">INPUT · LIVE PHYSICS REPLAY GATE</text>

          <!-- 3 animated streams -->
          <rect x="22" y="136" width="194" height="22" rx="1.5" fill="${pal.bg}" stroke="${pal.ink}" stroke-width="1"/>
          <circle class="lc-pulse" cx="33" cy="147" r="3" fill="${pal.ink}"/>
          <text x="42" y="150" font-family="JetBrains Mono, monospace" font-size="7.1" font-weight="500" fill="${pal.ink}">✓ Verified Rollout</text>
          <text x="208" y="150" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.ink}">loss = 1</text>

          <rect x="22" y="164" width="194" height="22" rx="1.5" fill="${pal.brickSoft}" stroke="${pal.brick}" stroke-dasharray="3 2"/>
          <text x="31" y="178" font-family="JetBrains Mono, monospace" font-size="7.1" fill="${pal.brick}">✗ Failed Replay</text>
          <text x="208" y="178" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.brick}">Discarded</text>

          <rect x="22" y="192" width="194" height="22" rx="1.5" fill="${GOLD_SOFT}" stroke="${GOLD}" stroke-dasharray="4 2"/>
          <text x="31" y="206" font-family="JetBrains Mono, monospace" font-size="7.1" fill="${pal.ink}">◐ Contact-Jammed Turn</text>
          <text x="208" y="206" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="6.8" font-weight="500" fill="${GOLD}">mask = 0</text>

          <text x="22" y="229" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">7 sim suites (84–92%) + 8–16% VLM</text>
          <text x="22" y="241" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.ink}">~550K verified episodes · 0% VLM drop</text>

          <!-- Arrow 1->2 -->
          <line x1="226" y1="179" x2="246" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
          <polygon points="245,175.8 251,179 245,182.2" fill="${GOLD}"/>

          <!-- Panel 2: Untruncated 278K Full-Episode Co-SFT -->
          <rect x="252" y="108" width="218" height="142" rx="2" fill="${pal.bg}" stroke="${pal.ink}" stroke-width="1.2"/>
          <text x="262" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.ink}">INSIDE STAGE 2 · 278K FULL-EPISODE</text>

          <!-- Untruncated multi-turn episode tape across 8-way Ulysses SP -->
          <rect x="264" y="136" width="194" height="32" rx="2" fill="${pal.inset}" stroke="${pal.ruleMid}"/>
          <text x="272" y="149" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${pal.muted}">8-WAY ULYSSES SP · ZERO SLICING</text>
          <g>
            ${[0,1,2,3,4,5,6,7].map(i => `
              <rect class="lc-grow" x="${272 + i * 22.5}" y="154" width="19" height="9" rx="1" fill="${i === 4 ? GOLD : pal.ink}" fill-opacity="${i === 4 ? 0.9 : 0.85}"/>
            `).join('')}
          </g>

          <!-- Dual-mode Think + 0-CoT Supervision -->
          <rect x="264" y="176" width="93" height="34" rx="2" fill="${GOLD_SOFT}" stroke="${GOLD}"/>
          <text x="310" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.4" font-weight="600" fill="${pal.ink}">Think Mode</text>
          <text x="310" y="203" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" fill="${pal.muted}">~22 tok kinematic CoT</text>

          <rect x="365" y="176" width="93" height="34" rx="2" fill="${pal.ink}"/>
          <text x="411" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.4" font-weight="600" fill="#FFFFFF">0-CoT Fast</text>
          <text x="411" y="203" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" fill="#D4D4D4">Direct JSON ΔEEF</text>

          <text x="264" y="226" font-family="JetBrains Mono, monospace" font-size="6.9" fill="${pal.muted}">LPT bin packing: idle 19.4% → 0.13%</text>
          <text x="264" y="239" font-family="JetBrains Mono, monospace" font-size="6.9" fill="${pal.ink}">Pointing + Spatial + OCR + Text anchors</text>

          <!-- Arrow 2->3 -->
          <line x1="470" y1="179" x2="490" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
          <polygon points="489,175.8 495,179 489,182.2" fill="${GOLD}"/>

          <!-- Panel 3: Stage 2 Unlocked Policy -->
          <rect x="496" y="108" width="212" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
          <text x="506" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">OUTPUT · UNIFIED MULTI-SUITE SFT</text>

          <text x="506" y="144" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">LIBERO-2000 (0-CoT / Think)</text>
          <text x="698" y="144" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.5" font-weight="600" fill="${pal.ink}">90.75 / 94.05%</text>
          <rect x="506" y="149" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect class="lc-grow" x="506" y="149" width="180" height="6" rx="1" fill="${pal.ink}"/>

          <text x="506" y="175" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">OOD LIBERO-Pro (Zero-Shot)</text>
          <text x="698" y="175" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.5" font-weight="600" fill="${GOLD}">73.95%</text>
          <rect x="506" y="180" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect class="lc-grow" x="506" y="180" width="142" height="6" rx="1" fill="${GOLD}"/>

          <text x="506" y="206" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">16-Bmk VLM (+4.93 pp vs Base)</text>
          <text x="698" y="206" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.5" font-weight="600" fill="${pal.ink}">73.09%</text>
          <rect x="506" y="211" width="192" height="6" rx="1" fill="${pal.track}"/>
          <rect class="lc-grow" x="506" y="211" width="140" height="6" rx="1" fill="${pal.ink}"/>

          <text x="506" y="238" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">Checkpoint: SPAR-9B-CoSFT (17/54 Dojo)</text>
        `;
      }

      // Stage 3: Online FDPO RL
      return `
        <!-- Panel 1: Parallel Closed-Loop Rollouts + Frontier -->
        <rect x="12" y="108" width="214" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
        <text x="22" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">ROLLOUT · G=8 LIVE SIM + FRONTIER</text>

        <!-- Mini live progress vs frontier graph -->
        <rect x="22" y="133" width="194" height="72" rx="1.5" fill="${pal.bg}" stroke="${pal.ruleMid}"/>
        <line x1="30" y1="194" x2="208" y2="194" stroke="${pal.rule}"/>
        <line x1="30" y1="152" x2="208" y2="152" stroke="${pal.rule}" stroke-dasharray="2 2"/>
        <!-- Raw progress with drop dip -->
        <polyline points="32,192 60,174 88,162 114,180 140,162 170,144 202,140" fill="none" stroke="${pal.brick}" stroke-width="1.35" stroke-dasharray="3 2"/>
        <!-- Monotone frontier m_t -->
        <polyline points="32,192 60,174 88,162 140,162 170,144 202,140" fill="none" stroke="${pal.ink}" stroke-width="2.1"/>
        <circle cx="88" cy="162" r="2.8" fill="${pal.ink}"/>
        <circle cx="114" cy="180" r="2.8" fill="${pal.brick}"/>
        <circle class="lc-pulse" cx="202" cy="140" r="3.4" fill="${GOLD}"/>
        <!-- SCAH cutoff marker -->
        <line x1="176" y1="136" x2="176" y2="200" stroke="${GOLD}" stroke-width="1.2" stroke-dasharray="3 2"/>
        <text x="179" y="198" font-family="JetBrains Mono, monospace" font-size="6.4" fill="${GOLD}">SCAH</text>
        <text x="32" y="145" font-family="JetBrains Mono, monospace" font-size="6.7" fill="${pal.ink}">m(t) frontier</text>
        <text x="114" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.3" fill="${pal.brick}">drop ≤ 0</text>

        <text x="22" y="223" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">All-fail: 40.1% → 7.0% · &gt;2× speed</text>
        <text x="22" y="237" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.ink}">0% VLM replay · pure online physics</text>

        <!-- Arrow 1->2 -->
        <line x1="226" y1="179" x2="246" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
        <polygon points="245,175.8 251,179 245,182.2" fill="${GOLD}"/>

        <!-- Panel 2: FDPO Credit + KL Anchor -->
        <rect x="252" y="108" width="218" height="142" rx="2" fill="${pal.bg}" stroke="${pal.ink}" stroke-width="1.2"/>
        <text x="262" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.ink}">INSIDE STAGE 3 · FDPO + KL ANCHOR</text>

        <rect x="264" y="135" width="194" height="24" rx="1.5" fill="${GOLD_SOFT}" stroke="${GOLD}"/>
        <text x="361" y="150" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="600" fill="${pal.ink}">G(t) = Σ γ^(u-t) r(u) · γ=0.94, β=0.5</text>

        <rect x="264" y="165" width="93" height="32" rx="1.5" fill="${pal.inset}" stroke="${pal.ruleMid}"/>
        <text x="310" y="179" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="500" fill="${pal.ink}">TB-Norm</text>
        <text x="310" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.4" fill="${pal.muted}">1/G · 0.5 σ_batch</text>

        <rect x="365" y="165" width="93" height="32" rx="1.5" fill="${pal.inset}" stroke="${pal.ruleMid}"/>
        <text x="411" y="179" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="500" fill="${pal.ink}">KL Anchor</text>
        <text x="411" y="191" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.4" fill="${pal.muted}">Preserves VLM</text>

        <rect x="264" y="204" width="194" height="22" rx="1.5" fill="${pal.ink}"/>
        <text x="361" y="218" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.1" font-weight="500" fill="#FFFFFF">System 2 → System 1 (0-CoT Reflex)</text>

        <text x="264" y="241" font-family="JetBrains Mono, monospace" font-size="6.9" fill="${pal.muted}">Cross-embodiment transfer w/ 0% replay</text>

        <!-- Arrow 2->3 -->
        <line x1="470" y1="179" x2="490" y2="179" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
        <polygon points="489,175.8 495,179 489,182.2" fill="${GOLD}"/>

        <!-- Panel 3: Final SPAR-9B Capabilities -->
        <rect x="496" y="108" width="212" height="142" rx="2" fill="${pal.inset}" stroke="${pal.rule}"/>
        <text x="506" y="124" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="500" fill="${pal.muted}">OUTPUT · FLAGSHIP SPAR-9B</text>

        <text x="506" y="144" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">LIBERO-2000 (0-CoT Fast)</text>
        <text x="698" y="144" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.6" font-weight="600" fill="${pal.ink}">99.55%</text>
        <rect x="506" y="149" width="192" height="6" rx="1" fill="${pal.track}"/>
        <rect class="lc-grow" x="506" y="149" width="191" height="6" rx="1" fill="${pal.ink}"/>

        <text x="506" y="172" font-family="JetBrains Mono, monospace" font-size="7.3" fill="${pal.ink}">OOD LIBERO-Pro</text>
        <text x="698" y="172" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.3" font-weight="600" fill="${GOLD}">80.25% (+27.0 vs π0.5)</text>
        <rect x="506" y="177" width="192" height="6" rx="1" fill="${pal.track}"/>
        <rect class="lc-grow" x="506" y="177" width="152" height="6" rx="1" fill="${GOLD}"/>

        <text x="506" y="200" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.ink}">RoboDojo (24/54)</text>
        <text x="698" y="200" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="7.2" font-weight="600" fill="${pal.ink}">12.27% (2.95× PEAR-27B)</text>
        <rect x="506" y="205" width="192" height="6" rx="1" fill="${pal.track}"/>
        <rect class="lc-grow" x="506" y="205" width="156" height="6" rx="1" fill="${pal.ink}"/>

        <text x="506" y="227" font-family="JetBrains Mono, monospace" font-size="7.2" fill="${pal.ink}">16-Bmk VLM: <tspan font-weight="600">73.25% (+5.09 pp)</tspan></text>
        <text x="506" y="240" font-family="JetBrains Mono, monospace" font-size="7" fill="${pal.muted}">92 ms LIBERO · 268 ms Real (1× 5090D)</text>
      `;
    }

    function render(key) {
      activeKey = key;
      const pal = getPal();
      const st = STAGES[key];
      const idx = st.idx;

      tabs.forEach(t => {
        const act = t.dataset.lcStage === key;
        t.classList.toggle('active', act);
        t.setAttribute('aria-selected', String(act));
      });

      const stageNodes = [
        { k: 'cpt', x: 146, title: 'STAGE 1 · CPT', sub1: '~500K Real + 65% VLM', sub2: '16K BFD · 3D Prior' },
        { k: 'sft', x: 306, title: 'STAGE 2 · CO-SFT', sub1: '7 Sim + 8–16% VLM', sub2: '278K · Replay Mask=0' },
        { k: 'rl',  x: 466, title: 'STAGE 3 · FDPO RL', sub1: 'G=8 Online Sim RL', sub2: 'Frontier · 0-CoT Reflex' }
      ];

      const stageSvg = stageNodes.map((n, i) => {
        const isAct = i === idx;
        const isDone = i < idx;
        const boxFill = isAct ? pal.inset : pal.bg;
        const boxStroke = isAct ? pal.ink : (isDone ? pal.seriesMid : pal.ruleMid);
        const boxSw = isAct ? 1.5 : 1;
        return `
          <g class="lc-node-hit" data-lc-hit="${n.k}" role="button" tabindex="0" aria-label="Inspect ${n.title}">
            <rect class="lc-stage-box" x="${n.x}" y="14" width="132" height="62" rx="2" fill="${boxFill}" stroke="${boxStroke}" stroke-width="${boxSw}"/>
            ${isAct ? `<rect x="${n.x}" y="14" width="132" height="3" fill="${GOLD}"/>` : ''}
            <text x="${n.x + 66}" y="32" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8" font-weight="${isAct ? '600' : '500'}" fill="${isAct ? pal.ink : pal.muted}">${isDone ? '✓ ' : ''}${n.title}</text>
            <text x="${n.x + 66}" y="47" text-anchor="middle" font-family="Inter, sans-serif" font-size="8.6" font-weight="${isAct ? '500' : '400'}" fill="${pal.ink}">${n.sub1}</text>
            <text x="${n.x + 66}" y="61" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.1" fill="${isAct ? GOLD : pal.muted}">${n.sub2}</text>
          </g>
        `;
      }).join('');

      // Active pointer notch connecting upper stage box down into the workbench
      const activeCenterX = stageNodes[idx].x + 66;
      const conn = (x1, x2, isFlow, isPassed) => `
        <line x1="${x1}" y1="45" x2="${x2 - 5}" y2="45" stroke="${isFlow ? GOLD : (isPassed ? pal.ink : pal.ruleMid)}" stroke-width="${isFlow ? 1.8 : 1.1}" class="${isFlow ? 'lc-flow-active' : ''}"/>
        <polygon points="${x2 - 6},42 ${x2},45 ${x2 - 6},48" fill="${isFlow ? GOLD : (isPassed ? pal.ink : pal.ruleMid)}"/>
      `;

      svgHost.innerHTML = `
        <svg viewBox="0 0 720 262" width="100%" aria-label="Full-lifecycle training stages from Base Qwen3.5-9B through CPT, Co-SFT, and FDPO RL to SPAR-9B">
          <!-- Left Anchor: Qwen3.5-9B Base -->
          <rect x="12" y="18" width="106" height="54" rx="2" fill="${pal.bg}" stroke="${pal.ruleMid}" stroke-width="1"/>
          <text x="65" y="36" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="7.8" font-weight="500" fill="${pal.ink}">Qwen3.5-9B</text>
          <text x="65" y="49" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.9" fill="${pal.muted}">Unmodified Base</text>
          <text x="65" y="61" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" fill="${pal.faint}">0.15% · 68.16% VLM</text>

          ${conn(118, 146, idx === 0, idx > 0)}
          ${conn(278, 306, idx === 1, idx > 1)}
          ${conn(438, 466, idx === 2, false)}
          ${conn(598, 624, idx === 2, false)}

          ${stageSvg}

          <!-- Right Anchor: SPAR-9B -->
          <rect x="624" y="18" width="84" height="54" rx="2" fill="${idx === 2 ? pal.ink : pal.inset}" stroke="${idx === 2 ? pal.ink : pal.ruleMid}" stroke-width="1.2"/>
          <text x="666" y="36" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.2" font-weight="600" fill="${idx === 2 ? '#FFFFFF' : pal.ink}">SPAR-9B</text>
          <text x="666" y="49" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.8" fill="${idx === 2 ? GOLD : pal.muted}">99.5% 0-CoT</text>
          <text x="666" y="61" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="6.6" fill="${idx === 2 ? '#D4D4D4' : pal.muted}">73.25% VLM</text>

          <!-- Downward connector from active stage to workbench -->
          <line x1="${activeCenterX}" y1="76" x2="${activeCenterX}" y2="96" stroke="${GOLD}" stroke-width="1.5" class="lc-flow-active"/>
          <polygon points="${activeCenterX - 4.5},95 ${activeCenterX},102 ${activeCenterX + 4.5},95" fill="${GOLD}"/>
          <line x1="12" y1="102" x2="708" y2="102" stroke="${pal.rule}" stroke-width="1"/>

          ${renderWorkbench(key, pal)}
        </svg>
      `;

      svgHost.querySelectorAll('[data-lc-hit]').forEach(g => {
        const pick = () => {
          elapsed = 0;
          render(g.getAttribute('data-lc-hit'));
        };
        g.addEventListener('click', pick);
        g.addEventListener('keydown', e => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            pick();
          }
        });
      });

      summaryHost.innerHTML = st.cards.map(c => `
        <div class="lc-card">
          <div class="lc-card-k">${c.k}</div>
          <div class="lc-card-v">${c.v}</div>
        </div>
      `).join('');

      if (footCap) footCap.textContent = st.foot;
      if (jumpLink) {
        jumpLink.setAttribute('href', st.jumpHref);
        jumpLink.textContent = st.jumpLabel;
      }
    }

    tabs.forEach(t => {
      t.addEventListener('click', () => {
        elapsed = 0;
        render(t.dataset.lcStage);
      });
    });

    if (nextBtn) {
      nextBtn.addEventListener('click', () => {
        elapsed = 0;
        const nextIdx = (ORDER.indexOf(activeKey) + 1) % ORDER.length;
        render(ORDER[nextIdx]);
      });
    }

    if (playBtn) {
      playBtn.addEventListener('click', () => {
        playing = !playing;
        playBtn.textContent = playing ? 'Pause' : 'Play';
        playBtn.classList.toggle('active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
        lastTs = performance.now();
      });
    }

    function tick(now) {
      const dt = Math.min(120, now - lastTs);
      lastTs = now;
      if (playing) {
        elapsed += dt;
        if (elapsed >= STAGE_MS) {
          elapsed = 0;
          const nextIdx = (ORDER.indexOf(activeKey) + 1) % ORDER.length;
          render(ORDER[nextIdx]);
        }
        if (progFill) {
          progFill.style.width = `${Math.min(100, (elapsed / STAGE_MS) * 100).toFixed(1)}%`;
        }
      }
      requestAnimationFrame(tick);
    }

    render('cpt');
    requestAnimationFrame(tick);
  }

  /* ========================================================================
     17. SECTION 07 — BIBTEX COPY
     ======================================================================== */
  function copyText(text, onDone) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(onDone).catch(() => {
        fallbackCopy(text);
        onDone();
      });
    } else {
      fallbackCopy(text);
      onDone();
    }
  }

  function fallbackCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (_) {}
    document.body.removeChild(ta);
  }

  function initBibtexCopy() {
    const bibCode = document.getElementById('bibtex-code');
    const copyBtns = [
      document.getElementById('copy-bibtex'),
      document.getElementById('toc-copy-bibtex')
    ].filter(Boolean);

    copyBtns.forEach(btn => {
      const orig = btn.textContent;
      btn.addEventListener('click', () => {
        if (!bibCode) return;
        copyText(bibCode.textContent.trim(), () => {
          btn.textContent = 'Copied';
          btn.classList.add('copied');
          setTimeout(() => {
            btn.textContent = orig;
            btn.classList.remove('copied');
          }, 1600);
        });
      });
    });
  }

  /* ========================================================================
     BOOTSTRAP
     ======================================================================== */
  document.addEventListener('DOMContentLoaded', () => {
    initScrollSpy();
    initDemoStage();
    initParadigmGrid();
    initMethodLifecycle();
    initMethodTokenizer();
    initMethodCPT();
    initMethodSFT();
    initMethodFDPO();
    initFdpoLab();
    initBenchmarks();
    initDojoPerTask();
    initVlmAudit();
    initEdgeWaterfall();
    initBibtexCopy();
  });
})();
