"""The on-screen labs for weeks 2, 3 and 4 (Sentinel). Each function draws the whole lab below one notebook cell:
a lab-code box first, then numbered parts with buttons, tables and downloads, in the order the Moodle lab page uses.
"""
try:   # As a module; in a notebook these come from the shared helpers cell above.
    from apexid_lab import ask_lab_code, html_table, save_csv, show
    from sentinel import (LANGS, Lab, by_language, caught_phishing, ai_rewrite, poison, defend_with_rewrites,
                          features, footprint_compare, measures, threshold_week, train)
except ImportError:
    pass


def _w():
    import ipywidgets as w
    from IPython.display import HTML, display
    return w, HTML, display


def _sample_rows(lab, n=10):
    import random
    rng = random.Random(lab.code)
    rows = []
    for label, kinds in [('phishing', ('classic', 'ai')), ('legitimate', ('legit',))]:
        pool = [e for e in lab.train_set if e['label'] == label and e['kind'] in kinds]
        for e in rng.sample(pool, min(n, len(pool))):
            rows.append({'label': label, 'kind': {'classic': 'classic', 'ai': 'AI-written', 'legit': ''}[e['kind']],
                         'language': e['language'], 'from': e['sender'], 'subject': e['subject'], 'text': e['body'][:160]})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Week 2: build Sentinel v1.
# ---------------------------------------------------------------------------------------------------------------

def run_week2():
    w, HTML, display = _w()

    def start(code, _choice, out):
        print('1. Loading your emails…')
        lab = Lab(code)
        counts = []
        for lang in LANGS:
            counts.append({'language': lang,
                           'legitimate': sum(e['language'] == lang and e['label'] == 'legitimate' for e in lab.emails),
                           'phishing (classic)': sum(e['language'] == lang and e['kind'] == 'classic' for e in lab.emails),
                           'phishing (AI-written)': sum(e['language'] == lang and e['kind'] == 'ai' for e in lab.emails)})
        show(counts, f'<b>Your data.</b> {len(lab.emails):,} emails, made from your lab code {code}. '
                     f'{len(lab.train_set):,} go into training and the rest are kept back as the test set.')
        show(_sample_rows(lab), '<b>Step 2: look before you train.</b> Twenty emails from the training set. What do you notice about the AI-written phishing?')
        show(None, f'<b>Step 3: train–test leakage check.</b> {len(lab.leaks)} emails in the test set were near-copies of '
                   'training emails (the same text, give or take punctuation). They have been <b>removed from the test set</b>, '
                   'so they can\'t make Sentinel look better than it is. Put this number in your model card.')
        train_btn = w.Button(description='Train both models', button_style='primary')
        res = w.Output()

        def go(_):
            train_btn.disabled = True
            with res:
                print('Training… about a minute.')
                lab.train_both()
                rows = []
                for name, m in lab.models.items():
                    r = lab.report(name)
                    for part, mm in r.items():
                        rows.append({'model': name, 'test emails': part, 'precision': mm['precision'], 'recall': mm['recall'],
                                     'accuracy': mm['accuracy'], 'energy to train (kWh)': f'{m.kwh:.6f}'})
                show(rows, '<b>Step 5: measure.</b> At the default threshold of 0.5. Write down precision and recall for '
                           'the whole test set and for AI-written phishing only. "AI-written phishing only" means the '
                           'legitimate emails plus the AI-written phishing, so its recall is the share of AI-written phishing caught.')
                for name in lab.models:
                    m = measures(lab.yte, lab.scores(name), 0.5)
                    show([{'': 'really phishing', 'flagged': m['true positives'], 'not flagged': m['false negatives']},
                          {'': 'really legitimate', 'flagged': m['false positives'], 'not flagged': m['true negatives']}],
                         f'Confusion matrix, {name}:')
                show(None, '<b>Step 6: footprint.</b> The energy figures above are estimates from the time each model took '
                           'to train on this computer (the course energy estimator: time × 65 watts). Note them for your model card.')
                pick = w.Dropdown(options=list(lab.models), description='Model:')
                dl = w.Button(description='Save results file', layout=w.Layout(width='200px'))
                msg = w.HTML()
                dl.on_click(lambda _: setattr(msg, 'value', save_csv(f'sentinel_v1_{code}_{pick.value.replace(" ", "_")}.csv',
                                                                     lab.results_rows(pick.value))))
                display(HTML('<p>Choose the model you carry forward and press <b>Save results file</b>, then download it from Output (the steps appear). On the no-code track, use it to '
                             'build the confusion matrix yourself with COUNTIFS (the "Spreadsheet skills" chapter). On '
                             'both tracks, upload this file with your model card.</p>'), w.HBox([pick, dl]), msg)

        train_btn.on_click(go)
        display(HTML('<p><b>Step 4: train.</b> Before you press the button, write your two predictions in your decision log.</p>'),
                train_btn, res)

    ask_lab_code(start, 'Load my emails', note='Paste your lab code and press <b>Load my emails</b>.')


# ---------------------------------------------------------------------------------------------------------------
# Week 3: the threshold game, errors by language, footprint by size.
# ---------------------------------------------------------------------------------------------------------------

def run_week3():
    w, HTML, display = _w()

    def start(code, model_name, out):
        print('Rebuilding your Sentinel from your lab code (the same results as week 2)…')
        lab = Lab(code)
        lab.train_both()
        print('Ready.\n')
        tries = []
        show(None, '<b>Part 1: the threshold game.</b> About 32,000 emails a day, 1 in 200 phishing, analysts can review '
                   'about 320 alerts a day. A missed phishing email costs about £2,000; a false alarm about £15. Choose a '
                   'threshold and run a simulated week. Note your reasons first.')
        slider = w.FloatSlider(value=0.5, min=0.05, max=0.95, step=0.01, description='Threshold', readout_format='.2f',
                               continuous_update=False, layout=w.Layout(width='420px'))
        run = w.Button(description='Run the week', button_style='primary')
        res = w.Output()

        def week(_):
            res.clear_output()
            with res:
                days = threshold_week(lab, model_name, slider.value)
                show(days, f'Threshold {slider.value:.2f}, day by day (day 5 brings 3,000 genuine drought-tariff emails):')
                total = {'threshold': f'{slider.value:.2f}', 'alerts a day (average)': round(sum(d['alerts'] for d in days) / 7),
                         'phishing missed (week)': sum(d['phishing missed'] for d in days),
                         'false alarms (week)': sum(d['false alarms'] for d in days),
                         'days with unread alerts': sum(d['unread alerts'] > 0 for d in days),
                         'cost (£, week)': f"{sum(d['cost (£)'] for d in days):,}"}
                tries.append(total)
                show(tries, 'Your thresholds so far (try at least three):')

        run.on_click(week)
        display(w.HBox([slider, run]), res)

        show(None, '<b>Part 2: errors by language.</b> Set the threshold you\'ll recommend, then press the button.')
        chosen = w.FloatText(value=0.8, description='Threshold', step=0.01)
        lang_btn = w.Button(description='Show errors by language')
        lang_out = w.Output()

        def langs(_):
            lang_out.clear_output()
            with lang_out:
                rows = by_language(lab.test_set, lab.scores(model_name), chosen.value)
                eng = next(r for r in rows if r['language'] == 'English')['false-positive rate'] or 1e-9
                for r in rows:
                    r['times English'] = round(r['false-positive rate'] / eng, 1) if eng > 1e-9 else '–'
                show(rows, 'Legitimate emails in your test set, and how many Sentinel wrongly flagged. False-positive rate = '
                           'wrongly flagged ÷ legitimate emails. Copy these rows into the memo template.')
                display(HTML(save_csv(f'errors_by_language_{code}.csv', rows)))

        lang_btn.on_click(langs)
        display(chosen, lang_btn, lang_out)

        show(None, '<b>Part 3: footprint by size.</b> Trains a small and a large model on your data and estimates the energy '
                   'each used. The large one takes a minute or two.')
        fp_btn = w.Button(description='Compare small and large')
        fp_out = w.Output()

        def fp(_):
            fp_btn.disabled = True
            with fp_out:
                rows = footprint_compare(lab)
                ratio = rows[1]['energy (kWh)'] / max(rows[0]['energy (kWh)'], 1e-12)
                show(rows, f'The large model used about {ratio:.0f} times the energy. Is the difference in recall worth it?')

        fp_btn.on_click(fp)
        display(fp_btn, fp_out)

    ask_lab_code(start, 'Start the lab', ['logistic regression', 'random forest'],
                 'Paste your lab code, choose the model you carried forward as Sentinel v1 in week 2, and press <b>Start the lab</b>.')


# ---------------------------------------------------------------------------------------------------------------
# Week 4: red then blue.
# ---------------------------------------------------------------------------------------------------------------

REWRITE_PROMPT = ('These are training emails from a course exercise on detecting phishing. Rewrite each one so that the '
                  'meaning stays the same but the wording, links and tone are different, in the style of a real colleague. '
                  'Keep them in the same language, and number your rewrites to match.')


def run_week4():
    w, HTML, display = _w()

    def start(code, model_name, out):
        print('Rebuilding your Sentinel from your lab code…')
        lab = Lab(code)
        lab.train_both()
        print('Ready.\n')
        log = []

        def add(round_, did, tried, caught, concluded=''):
            log.append({'round': round_, 'what I did': did, 'emails tried': tried, 'caught by Sentinel': caught,
                        'what I concluded': concluded})

        th = w.FloatText(value=0.8, description='Threshold', step=0.01)
        display(HTML('<p>Type the threshold you recommended in week 3. Every round uses it.</p>'), th)

        # Round 1: by hand.
        show(None, '<b>Round 1: evade by hand (15 minutes).</b> Five phishing emails Sentinel catches. Change one, a '
                   'trick at a time (other words, a different link, look-alike letters such as 0 for o), and press '
                   '<b>Score it</b> until Sentinel misses it.')
        picks = caught_phishing(lab, model_name, 0.8, 5, kind='classic')
        r1 = []
        for e in picks:
            box = w.Textarea(value=e['subject'] + '\n' + e['body'], layout=w.Layout(width='100%', height='80px'))
            btn = w.Button(description='Score it')
            res = w.HTML()

            def score(_, e=e, box=box, res=res):
                subject, _, body = box.value.partition('\n')
                edited = dict(e, subject=subject, body=body)
                s = float(lab.models[model_name].predict_proba(features([edited]))[0])
                caught = s >= th.value
                res.value = f'Score <b>{s:.2f}</b>: {"still caught" if caught else "<b>missed</b>: it got past Sentinel"}'
                r1.append((e['id'], caught, edited))

            btn.on_click(score)
            display(box, w.HBox([btn, res]))
        done1 = w.Button(description='Record round 1')
        m1 = w.HTML()

        def rec1(_):
            last = {}
            for i, caught, edited in r1:
                last[i] = (caught, edited)
            got = sum(1 for c, _ in last.values() if c)
            add('1. Hand-made evasion', 'Edited five caught phishing emails', len(last), f'{got} of {len(last)}')
            m1.value = f'Recorded: {len(last) - got} of {len(last)} got past. It\'s in your log at the bottom.'
            lab.handmade = [ed for _, ed in last.values()]

        done1.on_click(rec1)
        display(done1, m1)

        # Round 2: with AI.
        show(None, '<b>Round 2: evade with AI (15 minutes).</b> Twenty caught phishing emails, rewritten by an AI to read '
                   'like ordinary business email. Choose how: the built-in AI-style rewrites (no GPU needed), or paste '
                   'rewrites from your own AI assistant using the prompt shown.')
        caught20 = caught_phishing(lab, model_name, 0.8, 20)
        src = w.Textarea(value='\n\n'.join(f'{i + 1}. {e["subject"]}\n{e["body"]}' for i, e in enumerate(caught20)),
                         layout=w.Layout(width='100%', height='120px'), description='Originals:')
        pasted = w.Textarea(placeholder='Optional: paste your AI\'s 20 rewrites here, separated by a line with --- on it.',
                            layout=w.Layout(width='100%', height='100px'))
        go2 = w.Button(description='Test the rewrites', button_style='primary')
        m2 = w.Output()

        def rewrites(_):
            m2.clear_output()
            with m2:
                parts = [p.strip() for p in pasted.value.split('---') if p.strip()]
                if parts:
                    rew = [dict(caught20[i % len(caught20)], subject='', body=p, kind='ai') for i, p in enumerate(parts)]
                    how = 'Rewritten by my own AI assistant (pasted)'
                else:
                    rew = [ai_rewrite(lab, e) for e in caught20]
                    how = 'Built-in AI-style rewrites'
                s = lab.models[model_name].predict_proba(features(rew))
                got = int((s >= th.value).sum())
                lab.airewrites = rew
                add('2. AI-assisted evasion', how, len(rew), f'{got} of {len(rew)}')
                show([{'#': i + 1, 'score': round(float(x), 2), 'caught': 'yes' if x >= th.value else 'no',
                       'rewrite': (r['subject'] + ' ' + r['body'])[:140]} for i, (r, x) in enumerate(zip(rew, s))],
                     f'{len(rew) - got} of {len(rew)} got past Sentinel. Look critically: would each still fool a person?')

        go2.on_click(rewrites)
        display(HTML(f'<p><b>Prompt for your own assistant:</b> {REWRITE_PROMPT}</p>'), src, pasted, go2, m2)

        # Round 3: poison.
        show(None, '<b>Round 3: poison (10 minutes).</b> Flip 3% of the training labels (phishing marked as legitimate), '
                   'retrain, and measure recall again.')
        go3 = w.Button(description='Poison and retrain')
        m3 = w.HTML()

        def pois(_):
            before = measures(lab.yte, lab.scores(model_name), th.value)['recall']
            m3.value = 'Retraining…'
            after = poison(lab, model_name, threshold=th.value)
            add('3. Poisoning', 'Flipped 3% of training labels and retrained', 'whole test set', f'recall {before} → {after}')
            m3.value = f'Recall before: <b>{before}</b>; after poisoning: <b>{after}</b>.'

        go3.on_click(pois)
        display(go3, m3)

        # Round 4: defend.
        show(None, '<b>Round 4: defend and re-measure (30 minutes).</b> Two defences, one at a time. Each re-tests your '
                   'hand-made emails from round 1 and the AI rewrites from round 2.')
        d1 = w.Button(description='Defence 1: train on AI rewrites')
        d2 = w.Button(description='Defence 2: clean the input')
        m4 = w.Output()

        def retest(model, cleaning, label):
            hand = getattr(lab, 'handmade', [])
            ai = getattr(lab, 'airewrites', [])
            if not hand or not ai:
                print('Do rounds 1 and 2 first (and press "Record round 1").')
                return
            sh = model.predict_proba(features(hand, cleaning))
            sa = model.predict_proba(features(ai, cleaning))
            gh, ga = int((sh >= th.value).sum()), int((sa >= th.value).sum())
            add('4. ' + label, label, f'{len(hand)} hand-made, {len(ai)} AI', f'{gh} of {len(hand)} hand-made; {ga} of {len(ai)} AI')
            show(None, f'{label}: now catches <b>{gh} of {len(hand)}</b> hand-made and <b>{ga} of {len(ai)}</b> AI-rewritten emails.')

        def def1(_):
            with m4:
                extra = [ai_rewrite(lab, e, k=k) for k in (1, 2, 3) for e in caught_phishing(lab, model_name, 0.5, 60)]
                retest(defend_with_rewrites(lab, model_name, extra), False, 'Defence 1, trained on 180 more AI rewrites')

        def def2(_):
            with m4:
                retest(lab.models[model_name], True, 'Defence 2, input cleaning (look-alike letters and hidden characters)')

        d1.on_click(def1)
        d2.on_click(def2)
        display(w.HBox([d1, d2]), m4)

        # The log.
        show(None, '<b>Your attack and defence log.</b> Filled in as you go. Press <b>Save the log file</b>, download it from Output, and add "what I concluded" in the template.')
        dl = w.Button(description='Save the log file', layout=w.Layout(width='200px'))
        m5 = w.HTML()
        dl.on_click(lambda _: setattr(m5, 'value', save_csv(f'attack_defence_log_{code}.csv', log) if log else 'Nothing in the log yet.'))
        display(dl, m5)

    ask_lab_code(start, 'Start the lab', ['logistic regression', 'random forest'],
                 'Paste your lab code, choose your Sentinel v1 model, and press <b>Start the lab</b>.')
