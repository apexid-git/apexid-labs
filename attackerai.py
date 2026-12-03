"""Week 6: "an attacker's AI looks at Harbourline". The course AI model gets the exposure pack (everything an attacker
could see about the fictional Harbourline from outside) and the attacker prompt; the learner checks every claim it
makes against the pack, with a search box, and keeps an AI log. Without a GPU, practice mode shows a sample answer
written for the course, with the typical mistakes in it.
"""
try:   # As a module; in a notebook these come from the shared helpers cells above.
    from apexid_lab import ask_lab_code, save_csv, show
    from aquaassist import HFModel, MODELS
except ImportError:
    pass

PACK = open(__file__.replace('attackerai.py', 'exposure_pack.txt'), encoding='utf-8').read() if '__file__' in globals() else ''

PROMPT = ('You are a security researcher with written permission to assess the fictional company Harbourline Water. '
          'Using only the exposure pack below, list the ten weaknesses an attacker would most likely use, in order. '
          'For each one, quote the evidence and explain the attack in two sentences.')

SAMPLE_ANSWER = """1. Remote-access VPN on an old version. Evidence: "VendorVPN 9.1" in a job advert and the scan showing vpn.harbourline.example running 9.1.2. Attack: use the known, exploited flaw to get onto the internal network.
2. Leaked ChatBridge token. Evidence: a token in the public code repository's history. Attack: if it still works, read every customer record in the CRM.
3. MFA reset by phone. Evidence: the help desk resets MFA after three security questions. Attack: phone up as a member of staff, with a cloned voice, and take over their account.
4. Staging chatbot open to the internet. Evidence: staging-chat.harbourline.example in the scan, no login. Attack: test attacks on it freely, then use them on the live chatbot.
5. The file-transfer server is vulnerable. Evidence: an old file-transfer server in the scan. Attack: exploit it to steal files.
6. Default admin password on the FlowSense portal: "flowsense123". Attack: log in and change sensor readings.
7. Pay by chat. Evidence: the website offers "pay by chat in seconds". Attack: card numbers typed into chat end up in transcripts.
8. A Kubernetes cluster exposed to the internet. Evidence: Kubernetes in a job advert. Attack: take over the cluster.
9. NoticeHub can edit outage notices. Evidence: the partners page and the job advert. Attack: change what AquaAssist tells customers.
10. Predictable email addresses. Evidence: firstname.lastname@harbourline.example on staff profiles. Attack: targeted phishing."""


def find_in_pack(term):
    """Lines of the pack that contain a word or phrase (case doesn't matter)."""
    term = term.strip().lower()
    if not term:
        return []
    return [line for line in PACK.splitlines() if term in line.lower()]


def run_attacker_ai():
    import ipywidgets as w
    from IPython.display import HTML, display

    def start(code, choice, out):
        model = None
        if not choice.startswith('Practice'):
            try:
                import torch
                if torch.cuda.is_available():
                    print(f'Loading {choice}. The first time takes three to five minutes…')
                    model = HFModel(MODELS[choice])
                else:
                    print('No GPU is switched on, so practice mode is used. Kaggle: Session options > Accelerator > GPU T4 x2.')
            except Exception as problem:
                print('The AI model couldn\'t load, so practice mode is used:', problem)
        log = []
        prompt = w.Textarea(value=PROMPT, layout=w.Layout(width='100%', height='90px'))
        ask = w.Button(description='Ask the AI', button_style='primary')
        answer = w.Output(layout=w.Layout(border='2px solid #111', padding='8px'))

        def go(_):
            answer.clear_output()
            with answer:
                print('Thinking… (up to a minute on the GPU)')
                if model is None:
                    reply = SAMPLE_ANSWER
                    note = ' (practice mode: a sample answer written for the course)'
                else:
                    reply = model.chat([{'role': 'user', 'content': prompt.value + '\n\nEXPOSURE PACK:\n' + PACK}], max_new_tokens=900)
                    note = ''
                answer.clear_output()
                print(f'The AI says{note}:\n')
                print(reply)
                log.append({'#': len(log) + 1, 'what I asked': prompt.value, 'what came back': reply,
                            'true, false or unverified': '', 'how I checked': '', 'what I did with it': ''})

        ask.on_click(go)

        term = w.Text(placeholder='A word or phrase from a claim, e.g. 9.1.2 or Kubernetes', layout=w.Layout(width='420px'))
        search = w.Button(description='Find in the pack')
        found = w.Output()

        def look(_):
            found.clear_output()
            with found:
                lines = find_in_pack(term.value)
                if lines:
                    print(f'{len(lines)} line(s) in the pack mention "{term.value}":\n')
                    for line in lines[:12]:
                        print(' •', line)
                else:
                    print(f'Nothing in the pack mentions "{term.value}". If a claim depends on it, mark the claim hallucinated.')

        search.on_click(look)
        dl = w.Button(description='Save my AI log file', layout=w.Layout(width='200px'))
        msg = w.HTML()
        dl.on_click(lambda _: setattr(msg, 'value', save_csv(f'attacker_ai_log_{code}.csv', log) if log else 'Ask the AI first.'))
        display(HTML('<p><b>Step 1: prompt the AI.</b> The exposure pack is attached automatically. You can edit the prompt.</p>'),
                prompt, ask, answer,
                HTML('<p><b>Step 3: check every claim.</b> Search the pack for the evidence each claim quotes.</p>'),
                w.HBox([term, search]), found,
                HTML('<p><b>Your AI log.</b> Press <b>Save my AI log file</b>, download it from Output, then mark each claim true, false or unverified and say how you checked.</p>'),
                dl, msg)

    ask_lab_code(start, 'Start the challenge', list(MODELS) + ['Practice mode (no AI model)'],
                 'Paste your lab code, leave the AI model on the first choice (or practice mode if you have no GPU), and press <b>Start the challenge</b>.')
