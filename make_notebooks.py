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
        src += f'\n# ===== {m} =====\n' + open(os.path.join(HERE, m), encoding='utf-8').read()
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

**When you've finished,** press **Download session log (CSV)** under the chat, then, in Kaggle, open the **Output**
panel on the right (or the folder icon in Colab) if the file doesn't download by itself. Stop the session to save your
GPU hours: Kaggle, the power button at the top right; Colab, Runtime → Disconnect and delete runtime.
"""),
    helpers('aquaassist.py'),
    code("""
#@title Start
start_sandbox()
""", hidden=True),
])
