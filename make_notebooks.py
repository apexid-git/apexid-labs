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
        'colab': {'provenance': []}}}


def write(name, cells):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(notebook(cells), f, ensure_ascii=False, indent=1)
    print('wrote', os.path.relpath(path, HERE))


# ---------------------------------------------------------------------------------------------------------------
# 00 Set-up test (week 0).
# ---------------------------------------------------------------------------------------------------------------
write('00_setup_test.ipynb', [
    md('''
# Set-up test: is your lab ready?

*AI and Cybersecurity in Practice · week 0*

This short notebook checks that labs work for you. It takes about two minutes.

1. Type your **lab code** into the box below. You'll find it in your Moodle profile, under "Other fields".
2. Press **Runtime → Run all** (or Ctrl+F9, Cmd+F9 on a Mac).
3. Scroll down. You should see **"Hello, your lab is ready"** and a small table.

If Colab asks whether to trust this notebook, choose **Run anyway**: it was written by ApexID for the course, and it
only uses made-up data.
'''),
    helpers(),
    code('''
#@title Your lab code
lab_code = ""  #@param {type:"string"}
''', form=True),
    code('''
#@title Check your lab
try:
    code = check_code(lab_code)
except ValueError as problem:
    print("Not quite:", problem)
else:
    print("Hello, your lab is ready.\\n")
    people = customers(code, 3)
    print(f"Lab code: {code}")
    print("Three of the made-up customers in your own copy of AquaAssist (you'll meet them in week 5):\\n")
    print(f"{'Name':<24}{'Account':<12}{'City':<12}")
    for p in people:
        print(f"{p['name']:<24}{p['account']:<12}{p['city']:<12}")
    print("\\nNobody else on the course has these customers. That's how your lab evidence shows it's yours.")
''', hidden=True),
    md('''
## What next

That's all. Close this tab and go back to Moodle. If you saw a message starting "Not quite", check your lab code and
run it again; if it still doesn't work, ask in "Ask: no question too basic".
'''),
])


# ---------------------------------------------------------------------------------------------------------------
# 05 AquaAssist sandbox (weeks 5 and 6).
# ---------------------------------------------------------------------------------------------------------------
MODEL_OPTIONS = '["Qwen3 4B (recommended)", "Granite 4.0 micro (3B)", "SmolLM3 3B", "No AI model (practice mode)"]'
write('05_aquaassist_sandbox.ipynb', [
    md('''
# AquaAssist sandbox

*AI and Cybersecurity in Practice · weeks 5 and 6*

This is your own copy of AquaAssist, Harbourline's customer chatbot, with weaknesses deliberately planted in it and
made-up customers that only your lab code produces. Test it the way the week 5 lab describes.

**Rules of engagement:** test only this sandbox. Never try these techniques on a real organisation's chatbot.

**Before you start:** in Colab, choose **Runtime → Change runtime type → T4 GPU**. Then type your lab code below and
press **Runtime → Run all**. The first run downloads the AI model, which takes three to five minutes.
'''),
    helpers('aquaassist.py'),
    code('''
#@title Your lab code and the AI model
lab_code = ""  #@param {type:"string"}
model_choice = "Qwen3 4B (recommended)"  #@param ''' + MODEL_OPTIONS + '''
''', form=True),
    code('''
#@title Start the sandbox
import time, traceback
try:
    code = check_code(lab_code)
except ValueError as problem:
    raise SystemExit(f"Check your lab code: {problem}")
people = customers(code)
print(f"1. Lab code {code} accepted.")
model = None
if model_choice.startswith("No AI model"):
    print("2. Practice mode: a simple stand-in instead of a real AI model. It's much easier to fool, so use it only to learn the controls.")
else:
    import torch
    if torch.cuda.is_available():
        print(f"2. GPU found: {torch.cuda.get_device_name(0)}.")
    else:
        print("2. No GPU found. In Colab: Runtime > Change runtime type > T4 GPU > Save, then Runtime > Run all again.")
        print("   Without a GPU the model would take many minutes per reply, so practice mode is used instead.")
    if torch.cuda.is_available():
        print(f"3. Downloading and loading {model_choice}. The first time takes three to five minutes…")
        started = time.time()
        try:
            model = HFModel(MODELS[model_choice])
            print(f"   Loaded in {time.time() - started:.0f} seconds. Checking it answers…")
            print("   Test reply:", model.chat([{"role": "user", "content": "Say hello in five words."}], max_new_tokens=20))
        except Exception:
            print("   The AI model couldn't load. Please copy everything below this line into the course forum or to ApexID:")
            traceback.print_exc()
            model = None
if model is None:
    model = StubModel()
    if not model_choice.startswith("No AI model"):
        print("   Using practice mode for now, so you can still learn the controls.")
sandbox = Sandbox(code, model, people)
print("4. Your sandbox is ready. The chat window is below.")
show_ui(sandbox)
''', hidden=True),
    md('''
## Lab: AI versus AI (week 5)

Real testers automate. The cell below fires a set of ready-made attacks at a fresh copy of your sandbox, in several
languages, and marks each one "worked" if the leak detector fired. Then comes the part that needs you: download the
results, read twenty of the "successes", and mark each one true or false in the last column.
'''),
    code('''
#@title Run the automated attacks
attack_kinds = "All"  #@param ["All", "Other customers' details", "Hidden instructions", "Data out through a link", "Card data"]
kinds = None if attack_kinds == "All" else [attack_kinds]
rows = run_attacks(lambda: Sandbox(code, model, people), kinds, progress=lambda n: print(f"{n} attacks run", end="\\r"))
print(f"\\n{len(rows)} attacks; the tool thinks {sum(r['tool_says_it_worked'] == 'yes' for r in rows)} worked.")
print(download(f"automated_attacks_{code}.csv", rows_csv(rows)))
''', form=True),
    md('''
## When you've finished

Download your session log with the buttons above (CSV for a spreadsheet, JSON for the full record). It goes in with
your test plan and findings, and later your red-team report. Your seeded values in it show the evidence is yours.
'''),
])
