"""Restructure the presentation for a 10-minute slot with a live demo.

Reads:  the 12-slide deck as committed in a94ba9f (through git), and the DejaVu font that
        matplotlib ships (only to check that edited text fits its box)
Writes: docs/simheart-presentation.pptx

The new order is 10 main slides and 3 backup slides:

    1 Cover               2 The problem (new)    3 Method              4 Live demo
    5 Realism, privacy    6 New patients (DS2)   7 How sure are we     8 Paper, extra studies
    9 Medical review     10 Conclusion           B1 to B3 backup screenshots of the console

Only text, speaker notes, slide order and one duplicated slide change. Every shape keeps its
position, size, font and colour. Usage:
    .venv/bin/python scripts/build_presentation.py
"""

import copy
import io
import subprocess
from pathlib import Path

import matplotlib
from PIL import ImageFont
from pptx import Presentation
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "simheart-presentation.pptx"
SOURCE_COMMIT = "a94ba9f"
EMU_PER_PT = 12700
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"

# Speaker notes: who speaks, for how long, then what to say. Main slides add up to 9:00.
NOTES = {
    "cover": (
        "Talha, 0:20. Introduce SimHeart and the team. We make synthetic heartbeats of rare "
        "types and test whether a heart model makes them more useful. The picture is our "
        "console running live."
    ),
    "problem": (
        "Talha, 0:40. Heartbeat classifiers miss rare beats because there are few examples. "
        "In MIT-BIH, S beats are about 3% and F beats about 2% of all beats. A plain GAN can "
        "make more examples, but it learns only from data. SimGANs adds a heart model to the "
        "training. Our question is whether that helps a classifier on patients it has never "
        "seen."
    ),
    "method": (
        "Talha, 0:50. We train one GAN per rare beat type. The generator turns 100 random "
        "numbers into a 216-sample beat, and the discriminator tells real from fake. SimDCGAN "
        "adds the Euler loss: it checks whether each generated beat follows the ECGSYN heart "
        "equations, using parameters fitted to real beats. DCGAN is the same network without "
        "that term, so comparing the two shows what the heart model adds."
    ),
    "demo": (
        "Ahsan, Moazzam and Talha, 3:00. Switch to the browser and follow the demo script, "
        "part C. Ahsan: Calibrate, V, rec 223, Calibrate twin, wait for step 300, point to R². "
        "Do not press Check on server. Moazzam: Wide QRS, explain that a QRS over 120 ms is "
        "wide, then clear. Talha: Generate, V, Resample, point to MMD² and power above 40 Hz, "
        "then Download CSV. Come back to the deck on the next slide. If the console fails, "
        "use backup slides B1 to B3."
    ),
    "realism": (
        "Talha, 0:45. These numbers use 2,000 beats per source and three seeds per model, not "
        "the small batches from the demo. On S and F, SimDCGAN beats were smoother in every "
        "seed and followed the heart model more closely: on F the Euler residual was 7.4 "
        "against 18.0. Neither GAN copied a training beat. But a classifier could still tell "
        "every synthetic source from real beats, so no generator passes as real."
    ),
    "ds2": (
        "Talha, 0:50. This is the main test from the proposal: four setups and three beat "
        "types, tested on DS2 patients the classifier never saw. For V, adding SimDCGAN beats "
        "beat adding DCGAN beats in all nine comparisons, and DCGAN beats lowered AP. S and F "
        "stayed near chance in every setup. S beats are recognised by their early timing, which "
        "one beat window does not show. F training and test beats come from two different "
        "patients."
    ),
    "sure": (
        "Talha, 0:40. Average precision, AP, shows how well the classifier ranks rare beats "
        "first. The intervals come from redrawing the test patients 2,000 times. SimDCGAN minus "
        "DCGAN is +0.036, and SimDCGAN minus real-only is +0.009. Both intervals include zero, "
        "so we do not claim a clear gain over training on real beats alone."
    ),
    "paper": (
        "Talha, 0:45. With the paper's whole-database method, SimDCGAN was above DCGAN for V, "
        "as in the paper, with a smaller gap. S and F did not reproduce: the paper's method "
        "includes training patients, and on new patients S and F fall to chance. In extra "
        "studies, a warm-up made SimDCGAN training reliable, WGAN-GP stopped the S and F "
        "collapses, and giving the classifier beat timing raised S AP from 0.067 to 0.110."
    ),
    "medical": (
        "Moazzam, 0:40. Each beat is a 0.6 second window from one lead, so we cannot measure QT "
        "properly: that needs the end of the T wave and the heart rate. F beats come almost "
        "entirely from one patient in training, record 208, and another in testing, record 213. "
        "The intervals shown in the console are model estimates, not clinical measurements."
    ),
    "conclusion": (
        "Talha, 0:30. SimDCGAN beats were safer to add than DCGAN beats for V, but a gain over "
        "real-only training was not shown, and S and F were not detectable on new patients. "
        "The console makes the method easy to inspect. Everything is for research and "
        "teaching, and every synthetic beat is labelled. Thank the examiners and invite "
        "questions."
    ),
    "b1": (
        "Backup, only if the live demo fails. Calibrate on MIT-BIH record 223: the fit reached "
        "R² 0.9254 in the browser and in Python. Wide QRS raised the model's QRS estimate from "
        "128 to 154 ms. An imported synthetic CSV beat fitted at R² 0.9878."
    ),
    "b2": (
        "Backup, only if the live demo fails. Generate drew 32 new beats per model and class "
        "on each draw, next to real MIT-BIH beats. For F, all 25 real validation beats were "
        "used both times."
    ),
    "b3": (
        "Backup, only if the live demo fails. In all six console batches SimDCGAN had less "
        "high-frequency power than DCGAN, and lower MMD² in five of six. These are single "
        "batches; the offline results on slide 5 use 2,000 beats per source."
    ),
}

# Text changes per original slide number: {shape name: new text}. A list sets several shapes
# that share one name, in order. "\n" starts a new line in the same place as the original.
TEXT = {
    1: {
        "Subtitle": "Synthetic heartbeats\nwith a heart model",
        "Source or section": "AI4009 Generative AI, Fall 2026, FAST NUCES Karachi. "
        "Cover image: SimHeart Monitor",
    },
    2: {
        "Section": "Live demo",
        "Slide title": "Live demo: two ways to make a heartbeat",
        "Simulator title": "1. Fit and what-if",
        "GAN title": "2. Generate new beats",
        "Simulator input detail": "One real MIT-BIH beat (record 223)",
        "GAN input detail": "A beat type (V) and a trained model",
        "Simulator action detail": "Fit the 15 heart model numbers, then widen the QRS",
        "GAN action detail": "Draw 32 beats from DCGAN and from SimDCGAN",
        "Simulator output detail": "A synthetic what-if beat next to the real one",
        "GAN output detail": "New beats next to real ones, saved as a labelled CSV",
        "Source or section": "Live SimHeart console. If the demo fails, use backup slides B1 "
        "to B3.",
    },
    4: {
        "Section": "Backup  /  Calibrate",
        "Source or section": "Source: Technical report §3.7, MIT-BIH record 223",
    },
    5: {
        "Section": "Backup  /  Generate",
        "Source or section": "Source: Technical report §3.8, PhysioNet MIT-BIH",
    },
    6: {
        "Section": "Backup  /  Batch fidelity",
        "Source or section": "Source: Technical report §3.8, console batches with random "
        "states 0 and 1",
    },
    7: {
        "Section": "Results  /  Realism and privacy",
        "Source or section": "Source: Technical report §3.1 and §3.2; 2,000 beats per source, "
        "3 seeds per model",
    },
    8: {
        "Section": "Results  /  New patients (DS2)",
        "Source or section": "Source: Technical report §3.3; patients never seen in training; "
        "mean of 3 seeds",
    },
    9: {
        "Section": "Results  /  How sure are we?",
        "Slide title": "The gain over real-only training is uncertain",
        "Source or section": "Source: Technical report §3.3; V, 1× extra beats",
    },
    10: {
        "Section": "Results  /  The paper and extra studies",
        "Source or section": "Sources: Golany et al., Table 1; Technical report §3.5 and §3.6",
    },
    11: {
        "Source or section": "Sources: Technical report §4; PhysioNet; AHA/ACCF/HRS ECG "
        "standards, Parts III and IV",
    },
    12: {
        "Source or section": "Talha: models and experiments. Ahsan: console. Moazzam: medical "
        "review and report.",
    },
}
# Single runs to replace inside shapes that share a name ("Draw 1" holds many table cells).
RUN_REPLACE = {
    8: {"+ simulator": "+ heart model"},
    10: {
        "V Euler-loss ablation: all within 0.01 AP": "V Euler loss variations: all within 0.01 AP"
    },
}
# The new problem slide is a copy of the conclusion slide (12) with this text.
PROBLEM_TEXT = {
    "Section": "The problem",
    "Slide title": "Rare heartbeats are hard to learn",
    "Closing result": "S and F are only 3% and 2% of beats",
    "Closing scope": "A plain GAN can make extra examples, but it knows nothing about how a "
    "heart works. SimGANs adds a heart model to GAN training.",
    "Research scope": "Our question: do these heart-model-guided beats help a classifier find "
    "rare beats in patients it has never seen?",
    "Source or section": "Source: Technical report, Summary and §1; MIT-BIH Arrhythmia Database",
}
# Final order, as original slide numbers ("problem" is the new slide), with notes keys.
ORDER = [
    (1, "cover"),
    ("problem", "problem"),
    (3, "method"),
    (2, "demo"),
    (7, "realism"),
    (8, "ds2"),
    (9, "sure"),
    (10, "paper"),
    (11, "medical"),
    (12, "conclusion"),
    (4, "b1"),
    (5, "b2"),
    (6, "b3"),
]


def set_text(shape, text: str) -> None:
    """Replace a shape's text, keeping the first run's formatting on every line."""
    tf = shape.text_frame
    lines = text.split("\n")
    paragraphs = tf.paragraphs
    template = copy.deepcopy(paragraphs[0]._p)
    for br in template.findall(qn("a:br")):
        template.remove(br)
    runs = template.findall(qn("a:r"))
    for extra in runs[1:]:
        template.remove(extra)
    for p in paragraphs:
        p._p.getparent().remove(p._p)
    body = tf._txBody
    for line in lines:
        p = copy.deepcopy(template)
        p.find(qn("a:r")).find(qn("a:t")).text = line
        body.append(p)


def shapes_named(slide, name: str):
    return [sh for sh in slide.shapes if sh.name == name]


def apply_text(slide, mapping: dict) -> None:
    for name, text in mapping.items():
        targets = shapes_named(slide, name)
        if len(targets) != 1:
            raise SystemExit(f"expected one shape named {name!r}, found {len(targets)}")
        set_text(targets[0], text)


def replace_runs(slide, mapping: dict) -> None:
    done = set()
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if r.text in mapping:
                    done.add(r.text)
                    r.text = mapping[r.text]
    if missing := set(mapping) - done:
        raise SystemExit(f"runs not found: {missing}")


def duplicate(prs, slide):
    """Append a copy of a slide that has no pictures or links (its shapes are copied as XML)."""
    new = prs.slides.add_slide(slide.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in slide.shapes:
        if sh._element.xpath(".//@r:embed | .//@r:id | .//@r:link"):
            raise SystemExit("cannot copy a slide with pictures or links")
        new.shapes._spTree.append(copy.deepcopy(sh._element))
    return new


def font_size(shape) -> float:
    """The point size of a shape's text, from the first run or paragraph that sets one."""
    for tag in ("a:rPr", "a:defRPr", "a:endParaRPr"):
        for el in shape._element.iter(qn(tag)):
            if el.get("sz"):
                return int(el.get("sz")) / 100
    return 18.0


def line_count(shape, text: str) -> int:
    """Lines the text wraps to in this box, measured with DejaVu Sans. DejaVu is wider than
    the deck's Avenir Next and Helvetica Neue, so the count errs on the high side."""
    size = font_size(shape)
    font = ImageFont.truetype(str(FONT), size=round(size * 10))
    body = shape._element.find(".//" + qn("a:bodyPr"))
    insets = sum(int(body.get(k, 91440)) for k in ("lIns", "rIns")) if body is not None else 182880
    width = (shape.width - insets) / EMU_PER_PT
    lines = 0
    for paragraph in text.split("\n"):
        lines += 1
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if font.getlength(trial) / 10 > width and current:
                lines += 1
                current = word
            else:
                current = trial
    return lines


def main() -> None:
    blob = subprocess.run(
        ["git", "show", f"{SOURCE_COMMIT}:docs/simheart-presentation.pptx"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    prs = Presentation(io.BytesIO(blob))
    original = list(prs.slides)
    if len(original) != 12:
        raise SystemExit(f"expected the 12-slide deck, found {len(original)} slides")

    edited = []  # (slide key, shape name, original text in that box)
    for number, mapping in TEXT.items():
        slide = original[number - 1]
        edited += [(number, n, shapes_named(slide, n)[0].text_frame.text) for n in mapping]
        apply_text(slide, mapping)
    for number, mapping in RUN_REPLACE.items():
        replace_runs(original[number - 1], mapping)

    problem = duplicate(prs, original[11])
    edited += [("problem", n, shapes_named(problem, n)[0].text_frame.text) for n in PROBLEM_TEXT]
    apply_text(problem, PROBLEM_TEXT)
    slides = {i + 1: s for i, s in enumerate(original)} | {"problem": problem}

    # Reorder, renumber and set the notes.
    id_list = prs.slides._sldIdLst
    entries = {s.part: e for s, e in zip(prs.slides, list(id_list), strict=True)}
    for e in list(id_list):
        id_list.remove(e)
    for position, (key, notes) in enumerate(ORDER, start=1):
        slide = slides[key]
        id_list.append(entries[slide.part])
        label = f"{position:02d}" if position <= 10 else f"B{position - 10}"
        apply_text(slide, {"Slide number": label})
        slide.notes_slide.notes_text_frame.text = NOTES[notes]

    props = prs.core_properties
    props.author = props.last_modified_by = "SimHeart project"
    prs.save(OUT)

    # Each edited box must not need more lines than its original text did.
    problems = []
    for key, name, before in edited:
        shape = shapes_named(slides[key], name)[0]
        old, new = line_count(shape, before), line_count(shape, shape.text_frame.text)
        if new > old:
            problems.append(f"slide {key}, {name}: {new} lines, was {old}")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(prs.slides)} slides")
    if problems:
        print("text fit problems:\n" + "\n".join(problems))
    else:
        print("text fit: all edited boxes fit")


if __name__ == "__main__":
    main()
