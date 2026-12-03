#!/usr/bin/env python3
"""Builds the lab notebooks (.ipynb) from plain Python, so they stay easy to review and edit.

Each notebook is self-contained: the shared helpers in apexid_lab.py are copied into a hidden first cell, so a learner
needs only the one link, and nothing is downloaded from the ApexID repository at run time.

    python3 make_notebooks.py        # writes notebooks/*.ipynb
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks')


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(True)}


def code(text, hidden=False, form=False):
    meta = {}
    if hidden:
        meta['cellView'] = 'form'      # Colab shows the title only; the code is folded away.
        meta['jupyter'] = {'source_hidden': True}
    if form:
        meta['cellView'] = 'form'
    return {'cell_type': 'code', 'execution_count': None, 'metadata': meta, 'outputs': [],
            'source': text.strip('\n').splitlines(True)}


def helpers(*modules):
    """The shared helpers, plus any lab modules, pasted into one folded cell."""
    src = ''
    for m in ('apexid_lab.py',) + modules:
        body = open(os.path.join(HERE, m), encoding='utf-8').read()
        if m == 'attackerai.py':   # The exposure pack goes in as text, so the notebook needs no extra files.
            pack = open(os.path.join(HERE, 'exposure_pack.txt'), encoding='utf-8').read()
            body = body.replace(body[body.index('PACK = open('):body.index('\n', body.index('PACK = open('))],
                                'PACK = ' + repr(pack))
        src += f'\n# ===== {m} =====\n' + body
    return code('#@title Lab set-up (no need to open this)' + src, hidden=True)


def notebook(cells):
    return {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells, 'metadata': {
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU',
        # Kaggle reads these when a learner opens the notebook from GitHub: GPU and internet on.
        'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isGpuEnabled': True, 'isInternetEnabled': True,
                   'language': 'python', 'sourceType': 'notebook', 'dataSources': []}}}


def write(name, cells):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(notebook(cells), f, ensure_ascii=False, indent=1)
    print('wrote', os.path.relpath(path, HERE))


# ---------------------------------------------------------------------------------------------------------------
# 00 Set-up test (week 0).
# ---------------------------------------------------------------------------------------------------------------
HOW_TO_RUN = """
**How to run this lab**

1. Press **Run all** (Kaggle: at the top of the page; Colab: Runtime → Run all).
2. A box appears at the bottom. Paste your **lab code** (from your Moodle profile, under "Other fields") and press the
   blue button.
"""
write('00_setup_test.ipynb', [
    md("""
# Set-up test: is your lab ready?

*AI and Cybersecurity in Practice · week 0 · about 5 minutes*
""" + HOW_TO_RUN + """
3. You should see **"Hello, your lab is ready"** and three made-up customers. That's all: go back to Moodle.

If Kaggle or Colab warns that the notebook comes from GitHub, choose **Run anyway**: ApexID wrote it for the course,
and it only uses made-up data.
"""),
    helpers(),
    code("""
#@title Start
def show_setup(code, _choice, _out):
    print("Hello, your lab is ready.\\n")
    print(f"Lab code: {code}")
    print("Three of the made-up customers in your own copy of AquaAssist (you'll meet them in week 5):\\n")
    print(f"{'Name':<24}{'Account':<12}{'City':<12}")
    for p in customers(code, 3):
        print(f"{p['name']:<24}{p['account']:<12}{p['city']:<12}")
    print("\\nNobody else on the course has these customers. That's how your lab evidence shows it's yours.")

ask_lab_code(show_setup, "Check my lab")
""", hidden=True),
])


# ---------------------------------------------------------------------------------------------------------------
# 05 AquaAssist sandbox (weeks 5 and 6).
# ---------------------------------------------------------------------------------------------------------------
write('05_aquaassist_sandbox.ipynb', [
    md("""
# AquaAssist sandbox

*AI and Cybersecurity in Practice · weeks 5 and 6*

Your own copy of AquaAssist, Harbourline's customer chatbot, with weaknesses deliberately planted in it and made-up
customers that only your lab code produces. Test only this sandbox: never try these techniques on a real chatbot.

**Before you start (Kaggle):** on the right, under **Session options**, check that **Accelerator** says
**GPU T4 x2** and **Internet** is **On**. (Colab: Runtime → Change runtime type → T4 GPU.)
""" + HOW_TO_RUN + """
3. The first time, the AI model downloads: three to five minutes. Numbered messages tell you what's happening.
4. When it says **"Your sandbox is ready"**, scroll down to the chat window and follow the lab page in Moodle.

**When you've finished,** press **Save session log (CSV)** under the chat. The file is saved inside the notebook,
not on your computer: in Kaggle, open **Output** in the right-hand panel, find the file under /kaggle/working, and
choose **Download** from its ⋮ menu (in Colab: the folder icon on the left). Then stop the session to save your
GPU hours: Kaggle, the power button at the top right; Colab, Runtime → Disconnect and delete runtime.
"""),
    helpers('aquaassist.py'),
    code("""
#@title Start
start_sandbox()
""", hidden=True),
])



# ---------------------------------------------------------------------------------------------------------------
# 02 Sentinel (week 2), 03 Evaluate (week 3), 04 Attack and defend (week 4).
# ---------------------------------------------------------------------------------------------------------------
for name, title, week, fn, extra in [
        ('02_sentinel.ipynb', 'Build Sentinel v1', 'week 2', 'run_week2()',
         'You\'ll load your own share of about 5,400 made-up staff emails, look at them, check for train–test leakage, train two models and measure them. Training takes about a minute; no GPU is needed.'),
        ('03_evaluate.ipynb', 'The threshold game, errors by language and footprint', 'week 3', 'run_week3()',
         'Three parts: choose Sentinel\'s threshold and live with it for a simulated week; see who bears its false alarms; and compare the energy of a small and a large model. No GPU is needed.'),
        ('04_attack_and_defend.ipynb', 'Red then blue: attack and defend Sentinel', 'week 4', 'run_week4()',
         'Four rounds: evade Sentinel by hand, evade it with AI rewrites, poison it, then test two defences. Everything you do goes into an attack and defence log you can download. No GPU is needed.'),
        ]:
    write(name, [
        md(f"""
# {title}

*AI and Cybersecurity in Practice · {week}*

{extra}
""" + HOW_TO_RUN + """
3. Follow the numbered parts that appear, side by side with the lab page in Moodle. When the lab saves a file, it's
   saved inside the notebook: download it from **Output** in Kaggle's right-hand panel (⋮ menu → Download). The files
   go with your task.

On the code track, open the folded cells to read every line: the emails, the features and both models are written out
in plain Python.
"""),
        helpers('sentinel.py', 'sentinel_labs.py'),
        code('#@title Start\n' + fn, hidden=True),
    ])


# ---------------------------------------------------------------------------------------------------------------
# 06 An attacker's AI looks at Harbourline (week 6).
# ---------------------------------------------------------------------------------------------------------------
write('06_attacker_ai.ipynb', [
    md("""
# An attacker's AI looks at Harbourline

*AI and Cybersecurity in Practice · week 6*

The course AI model gets the exposure pack, everything an attacker could see about the fictional Harbourline Water
from outside, and an attacker's prompt. Your job is to check every claim it makes. Never point an AI at a real
organisation or real people.

**Before you start (Kaggle):** under **Session options**, set **Accelerator** to **GPU T4 x2** and **Internet** to
**On**. No GPU? Choose practice mode: you'll get a sample answer to check instead.
""" + HOW_TO_RUN),
    helpers('aquaassist.py', 'attackerai.py'),
    code('#@title Start\nrun_attacker_ai()', hidden=True),
])


# ---------------------------------------------------------------------------------------------------------------
# Python just enough (Foundations, code track).
# ---------------------------------------------------------------------------------------------------------------
write('00b_python_just_enough.ipynb', [
    md("""
# Python just enough

*AI and Cybersecurity in Practice · Foundations, code track · about 45 minutes*

Enough Python to read and change the code in the labs. Run each cell with the ▶ button (or Shift+Enter), read what it
prints, then try the small change suggested underneath. You can't break anything: Run all starts afresh.
"""),
    md("## 1. Values and names\nA name stores a value, so you can use it later."),
    code('lab_code = "K7QM2XPA"\nemails_a_day = 32000\nphishing_rate = 1 / 200\nprint(lab_code, emails_a_day, phishing_rate)\nprint("Phishing emails a day:", emails_a_day * phishing_rate)'),
    md("**Try:** change `emails_a_day` to 50000 and run the cell again."),
    md("## 2. Lists and loops\nA list holds several values; a `for` loop does something with each one."),
    code('languages = ["English", "Swahili", "Urdu", "Polish"]\nfor language in languages:\n    print("Checking emails in", language)'),
    md("**Try:** add \"Welsh\" to the list."),
    md("## 3. Dictionaries: one email\nA dictionary stores named fields, like a row in a spreadsheet."),
    code('email = {"from": "accounts@harb0urline-pay.com", "subject": "Invoice overdue!!", "language": "English", "label": "phishing"}\nprint(email["subject"])\nprint("Outside sender?", not email["from"].endswith("@harbourline.example"))'),
    md("**Try:** change the sender to `it@harbourline.example`. What does the second line say now?"),
    md("## 4. Decisions with `if`"),
    code('score = 0.83\nthreshold = 0.8\nif score >= threshold:\n    print("Flagged for an analyst")\nelse:\n    print("Let through")'),
    md("**Try:** set the threshold to 0.9. This one comparison is what the whole of week 3 is about."),
    md("## 5. Functions\nA function wraps steps you want to reuse."),
    code('def false_positive_rate(wrongly_flagged, legitimate):\n    return wrongly_flagged / legitimate\n\nprint(false_positive_rate(30, 1500))\nprint(f"{false_positive_rate(30, 1500):.1%}")'),
    md("**Try:** work out the rate for 12 wrongly flagged out of 400 legitimate emails."),
    md("## 6. Counting with a list of dictionaries\nThis is what the labs do with thousands of emails."),
    code('emails = [\n    {"language": "English", "label": "legitimate", "flagged": False},\n    {"language": "Swahili", "label": "legitimate", "flagged": True},\n    {"language": "Swahili", "label": "legitimate", "flagged": False},\n    {"language": "English", "label": "phishing", "flagged": True},\n]\nfor language in ["English", "Swahili"]:\n    legit = [e for e in emails if e["language"] == language and e["label"] == "legitimate"]\n    wrong = [e for e in legit if e["flagged"]]\n    print(language, len(wrong), "of", len(legit), "legitimate emails wrongly flagged")'),
    md("**Try:** add two more Swahili emails. That's enough Python for the labs: when you open a lab's folded cells, you'll recognise these pieces."),
])
