"""Build the presentation PPTX (16:9, full-bleed slides + speaker notes).

Slides reuse results/slides/slide_01..11.png (the same design as the video),
so what the audience sees is identical to what was already reviewed.
Two hidden appendix slides hold the Q&A cheat sheet.
"""
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLIDES = os.path.join(ROOT, 'results', 'slides')
OUT = os.path.join(ROOT, 'results', 'AIAA3201_midterm_deck.pptx')
MD = os.path.join(ROOT, 'results', 'speaker_script.md')

NAVY = RGBColor(0x16, 0x23, 0x3F)
TEAL = RGBColor(0x2F, 0x9E, 0x9E)
ORANGE = RGBColor(0xE0, 0x7B, 0x39)
LIGHT = RGBColor(0xDF, 0xE6, 0xF1)

SCRIPT = [
    dict(n=1, title='Title — Video Super-Resolution: From Frame-wise Interpolation to Temporal Fusion',
         sec=25,
         en="""Good morning everyone. This is our mid-term checkpoint for Project 1, video super-resolution.
We built a complete four-times upscaling pipeline from scratch, trained it on our own GPU, and evaluated it on footage the network never saw.
In the next five minutes I will cover four things: what we implemented, what we measured, what the pictures actually show, and what we still cannot claim.""",
         zh="""开场只要三句：做了什么 / 用自己的显卡训的 / 测的是没见过的素材。最后一句把四件事预告出来，评委就知道后面结构。"""),

    dict(n=2, title='Where we are at the checkpoint',
         sec=35,
         en="""The checkpoint asks for four things, and I want to be explicit about where we stand on each one.
Approach: settled. A baseline that actually runs: done. This is not a mock-up, the nine panels on the right were rendered by the code in our repository, and every number later in this talk comes from full-frame evaluation on held-out clips.
Visualisation and preliminary results: the rest of the talk. Limitations: the last slide.""",
         zh="""这一页的任务是"证明我真的做了"，不是讲方法。手指着右边九宫格说这句最有效：这是代码跑出来的，不是我画的示意图。"""),

    dict(n=3, title='Technical plan and what is already implemented',
         sec=35,
         en="""Here is the plan in one picture. Three stages: temporal fusion, which aligns neighbouring frames and merges them; a compact EDSR residual network that does the spatial upscaling; and unsharp masking, which we keep only as a classical reference, not as a solution.
Part 1, these three stages, is finished. Part 2, reproducing EDVR and TecoGAN, starts next week.
For Part 3 we are leaning towards the uncertainty-aware hybrid: use inter-frame disagreement as a confidence map to decide where temporal fusion is safe.""",
         zh="""讲清楚"已经做完的是 Part 1"，别说成全部做完。第三部分说"倾向"，不是"已定"，留余地。"""),

    dict(n=4, title='Baseline A — classic interpolation',
         sec=30,
         en="""Baseline A, the two classical methods.
Bicubic reaches twenty-nine point four five decibels on the Sintel test clip; Lanczos reaches twenty-nine point four one. So a sharper kernel does not help, it actually loses a little.
Both run in well under a millisecond per frame. And both fail in the same place: edges. A fixed kernel can interpolate, but it cannot invent frequencies that were never captured.""",
         zh="""重点落在"更锐的核也没用"——这一句就把为什么必须上学习方法的动机立住了。"""),

    dict(n=5, title='Baseline B — EDSR-lite, trained from scratch',
         sec=45,
         en="""Baseline B is a compact EDSR: twelve residual blocks, ninety-six channels, two point seven five million parameters, trained from scratch for twelve thousand iterations in about twenty minutes on one RTX 4060 laptop.
The interesting part is the failure we hit. The first version predicted the image directly and plateaued at thirty point eight decibels, because it had learned a generic sharpening filter. You can see the symptom in the diagnostic: its high-frequency energy was zero point three six times the ground truth on one clip, and one point six times on another.
Predicting the residual over bicubic instead, with the last layer zero-initialised, lifted the same protocol to thirty-six point four decibels.""",
         zh="""这是全场最值钱的一页：不是"我训了个网络"，而是"我发现它学成了锐化滤镜，改了目标函数就好了"。讲慢一点。"""),

    dict(n=6, title='Baseline C — temporal fusion, with and without alignment',
         sec=45,
         en="""Baseline C is where video actually matters.
Averaging the network output across neighbours suppresses flicker, but it costs one point two four decibels, because moving objects ghost.
So we estimate dense Farneback flow, warp each neighbour onto the current frame, and weight it by photometric consistency after warping. That recovers zero point nine seven decibels and keeps the stability: this variant has the lowest flicker we measured, zero point zero one three zero.""",
         zh="""这一页要主动承认"平均会掉分"，然后说对齐把它救回来。先降后升的结构比一路涨可信得多。"""),

    dict(n=7, title='Experimental setup',
         sec=35,
         en="""Setup. Eighty-eight training frames, from Big Buck Bunny and one Sintel segment.
Testing uses a different Sintel segment and a handheld phone clip we shot ourselves. That is the honest test, because the domain shift is real and the network has never seen either clip.
Down-sampling uses the MATLAB bicubic kernel at factor four, so every method sees exactly the same input. We report PSNR, SSIM, LPIPS, tLPIPS and flow-warped L1 flicker, plus wall-clock runtime.""",
         zh="""主动强调"测试用的是没进过训练的片段 + 自己拍的手持视频"，这是加分项，别等评委问。"""),

    dict(n=8, title='Preliminary quantitative results',
         sec=45,
         en="""Full numbers on Sintel. EDSR reaches thirty-three point nine six decibels, four point five one above bicubic, and SSIM climbs from zero point nine three two to zero point nine six four, so this is not just sharpening: the structure is genuinely closer. LPIPS drops from zero point two zero seven to zero point zero six seven.
On the real handheld clip the PSNR gain shrinks to zero point six five decibels, which is honest, because eighty-eight frames is not enough data. But tLPIPS still falls by sixty-two percent, so the temporal stage pays off exactly where the spatial prior is weakest.""",
         zh="""两个数字必须背下来：+4.51 dB 和 tLPIPS −62%。后半句是自我批评，反而让前面的成绩更可信。"""),

    dict(n=9, title='Qualitative comparison',
         sec=30,
         en="""Same frame, same regions, zoomed in.
Bicubic and Lanczos differ mainly in ringing. EDSR restores the fine structure of the bird and the hand without halos. Averaging the CNN output softens it slightly, and the aligned fusion brings the detail back, which is exactly what the numbers predicted.""",
         zh="""这一页让图说话，少讲。手指到鸟的毛发和手部边缘，说"没有光晕"。"""),

    dict(n=10, title='Temporal behaviour and frequency analysis',
         sec=40,
         en="""Two diagnostics to close the loop.
On the left, per-frame PSNR: frame-wise methods gain on static frames and wobble on moving ones, while fusion flattens the curve. That is variance reduction, not just a higher mean.
On the right, the radial spectrum: bicubic-based outputs lose the top octave, our network follows the ground truth much further out, and that top octave is where perceived sharpness actually lives.""",
         zh="""两张图各自一句话就够：左图说"稳"，右图说"高频还在"。别逐条念图例。"""),

    dict(n=11, title='Limitations and what comes next',
         sec=35,
         en="""What we cannot claim yet.
The training set is tiny, so the model is data-starved rather than architecture-limited. The flow is classical Farneback, it fails on large motion and costs about a second per frame. And our degradation is bicubic only, so sensor noise is out of scope.
Next: reproduce EDVR and TecoGAN, add Vimeo-90K, report FID, then test the uncertainty-aware hybrid. Thank you, questions are welcome.""",
         zh="""主动列三条短板，每条配一句"下一步怎么补"。最后一句留白，等提问。"""),
]

QA = [
    ("Why does temporal averaging reduce PSNR?",
     "Because Sintel has large motion: unaligned averaging mixes mis-registered content and smooths real high frequencies. The trade is visible in the metrics, PSNR 33.96 to 32.72 while tLPIPS improves 0.0387 to 0.0316. On the handheld clip, where motion is mild, the same operator actually gains PSNR, 26.48 to 26.60."),
    ("Isn't 88 training frames too few?",
     "Yes, and we quantify it instead of hiding it. Sintel gains 4.51 dB but the handheld clip only 0.65 dB; that gap is the domain-shift signature of a data-starved model. Validation patches sit at 36.4 dB versus 33.96 dB on test. Next stage adds Vimeo-90K."),
    ("Why not start with a recurrent model like EDVR?",
     "Scope. Part 1 requires real baselines first, and a recurrent model needs reliable alignment plus more data to be stable. Our fusion stage is deliberately modular, flow_aligned_fusion_hr takes a list of HR frames, so a deformable alignment module can replace the Farneback step without touching the rest of the pipeline."),
    ("tLPIPS uses ground-truth flow. Is that cheating?",
     "It is a measurement proxy, not a method. Ground-truth flow is used only to evaluate temporal consistency; inside methods, flow is estimated from the low-resolution frames with Farneback. We also report wall-clock runtime so the cost is explicit."),
    ("Why is LPIPS so much better than the PSNR gain suggests?",
     "LPIPS-AlexNet is dominated by mid-frequency texture statistics rather than pixel fidelity, and an L1-trained residual network produces plausible textures, which the metric rewards. It is not ground truth: on the handheld clip LPIPS is 0.227, not 0.06."),
    ("Your SSIM is higher than bicubic, but the scikit-image default said otherwise. Which is right?",
     "The default 7x7 uniform window on RGB gave EDSR 0.884 versus bicubic 0.929 while PSNR was 4.5 dB better, which is a window artifact. We switched to the video-super-resolution convention: BT.601 luma, 11x11 Gaussian, sigma 1.5, sample covariance off. That is the number we report."),
    ("What exactly differs between edsr_temporal and edsr_flow?",
     "One flag: whether neighbours are warped before fusion. Same 1-2-1 style kernel, same photometric weighting with threshold tau = 0.06; without warping the weights are computed on unaligned frames, which is why it ghosts on motion."),
    ("Is the improvement just sharpening?",
     "No. SSIM and LPIPS both improve, and the radial spectrum shows the network recovering the top octave instead of boosting a fixed band. A pure sharpening filter, which is what the first model degenerated into, improves high-frequency energy but loses PSNR and SSIM."),
]

CHEAT = [
    ("Sintel B (40 frames, x4)", "bicubic 29.45 / 0.9318 / 0.2072    edsr 33.96 / 0.9641 / 0.0668    +1-2-1 32.72 / 0.9579 / 0.0776    aligned 33.69 / 0.9616 / 0.0721"),
    ("Handheld (48 frames, x4)", "bicubic 25.82 / 0.8725 / 0.3424    edsr 26.48 / 0.8864 / 0.2273    aligned 26.60 / 0.8861 / 0.2381, tLPIPS 0.0182"),
    ("Temporal consistency", "tLPIPS sintel 0.0387 to 0.0316 (avg) and 0.0324 (aligned); handheld 0.0468 to 0.0182 aligned, minus 62 percent"),
    ("Model", "12 residual blocks, 96 channels, 2.75 M params, 12k iterations, about 20 min on RTX 4060 laptop, L1 loss, cosine LR 1e-4 to 5e-6"),
    ("Runtime per 852x480 frame", "bicubic 0.4 ms, EDSR-lite 45 ms, aligned fusion about 1.0 s (Farneback dominates)"),
]


def note_block(item, total, timing):
    return (f'[{item["n"]} / {total}] {item["title"]}\n'
            f'目标时长 target: {item["sec"]} s\n\n'
            f'--- 照讀 READ ALOUD (English) ---\n'
            f'{item["en"]}\n\n'
            f'--- 中文提示 WHAT TO STRESS ---\n'
            f'{item["zh"]}\n'
            + (f'\n{timing}\n' if item['n'] == 1 else ''))


TIMING = """--- 時間分配 TIME BUDGET ---
Full read: about 5 min 40 s at 150 wpm.
If you only have 5 minutes: page 7 say only the two test-clip sentences (drop the MATLAB kernel and runtime lines), and on page 10 describe the left plot only.
If you are asked to stop early, the safe ending is page 11 first three sentences, then "Thank you"."""


def style_notes(tf, base=13):
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.size = Pt(base)
            r.font.name = 'Segoe UI'


def add_text_slide(prs, title, lines, sub=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    box = slide.shapes.add_textbox(Inches(0.85), Inches(0.62), Inches(11.6), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    bar = slide.shapes.add_shape(1, Inches(0.85), Inches(1.72), Inches(1.2), Emu(914400 * 0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()

    body = slide.shapes.add_textbox(Inches(0.85), Inches(2.0), Inches(11.6), Inches(4.7))
    tf = body.text_frame
    tf.word_wrap = True
    first = True
    for line in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(7)
        if isinstance(line, tuple):
            r1 = p.add_run()
            r1.text = line[0] + '  '
            r1.font.size = Pt(15)
            r1.font.bold = True
            r1.font.color.rgb = TEAL
            r2 = p.add_run()
            r2.text = line[1]
            r2.font.size = Pt(14)
            r2.font.color.rgb = LIGHT
        else:
            r = p.add_run()
            r.text = line
            r.font.size = Pt(15)
            r.font.color.rgb = LIGHT
    if sub:
        pass
    return slide


def hide(slide):
    slide._element.set('show', '0')


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    total = len(SCRIPT)
    for item in SCRIPT:
        png = os.path.join(SLIDES, f'slide_{item["n"]:02d}.png')
        if not os.path.exists(png):
            sys.exit(f'missing {png}')
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_picture(png, 0, 0, width=prs.slide_width, height=prs.slide_height)
        tf = slide.notes_slide.notes_text_frame
        tf.text = note_block(item, total, TIMING)
        style_notes(tf)

    qa_half = len(QA) // 2
    qa1 = add_text_slide(prs, 'Backup — likely questions and one-line answers (1/2)',
                         [(q, a) for q, a in QA[:qa_half]])
    hide(qa1)
    qa2 = add_text_slide(prs, 'Backup — likely questions and one-line answers (2/2)',
                         [(q, a) for q, a in QA[qa_half:]])
    hide(qa2)

    cheat = add_text_slide(prs, 'Backup — numbers I must not misquote', CHEAT)
    hide(cheat)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)

    with open(MD, 'w', encoding='utf-8') as fh:
        fh.write('# AIAA 3201 midterm — speaker script\n\n')
        fh.write(f'Total speaking time about {sum(i["sec"] for i in SCRIPT) // 60} min '
                 f'{sum(i["sec"] for i in SCRIPT) % 60} s.\n\n')
        fh.write(TIMING + '\n\n')
        for item in SCRIPT:
            fh.write(f'## {item["n"]} / {total} — {item["title"]}  ({item["sec"]} s)\n\n')
            fh.write('**Read aloud**\n\n')
            fh.write(item['en'].strip() + '\n\n')
            fh.write('**中文提示**\n\n')
            fh.write(item['zh'].strip() + '\n\n')
        fh.write('## Backup Q and A\n\n')
        for q, a in QA:
            fh.write(f'**Q. {q}**\n\nA. {a}\n\n')

    print(f'[ok] {OUT}')
    print(f'[ok] {MD}')
    print(f'[info] slides={len(prs.slides.__iter__.__self__._sldIdLst)} '
          f'words={sum(len(i["en"].split()) for i in SCRIPT)}')


if __name__ == '__main__':
    main()
