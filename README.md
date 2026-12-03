# ApexID Labs

Lab notebooks for **AI and Cybersecurity in Practice**, an eight-week course by [ApexID](https://apexid.co).

Learners open each lab from the course in Moodle (Kaggle is the main route, Colab the alternative), press Run all,
and paste their personal lab code into the box that appears.
Each lab code produces its own made-up data, so every learner's results are their own.

| Notebook | Week | What it does |
|---|---|---|
| [00 Set-up test](notebooks/00_setup_test.ipynb) | 0 | Checks your lab works. |
| [00b Python just enough](notebooks/00b_python_just_enough.ipynb) | Foundations | Optional primer for the code track. |
| [02 Sentinel](notebooks/02_sentinel.ipynb) | 2 | Your own share of about 5,400 made-up staff emails; train and measure two phishing detectors. |
| [03 Evaluate](notebooks/03_evaluate.ipynb) | 3 | The threshold game, errors by language, and small versus large model energy. |
| [04 Attack and defend](notebooks/04_attack_and_defend.ipynb) | 4 | Evade, poison and defend your detector; an attack and defence log. |
| [05 AquaAssist sandbox](notebooks/05_aquaassist_sandbox.ipynb) | 5 and 6 | A deliberately weak copy of a fictional water company's customer chatbot, for authorised testing practice. GPU. |
| [06 An attacker's AI](notebooks/06_attacker_ai.ipynb) | 6 | An AI model reads a fictional exposure pack; you check its claims. GPU, or practice mode. |

`files/` has two practice spreadsheets; `offline/` has each lab's results for a shared demo code, for learners who
can't run the labs.

Open in Kaggle: `https://www.kaggle.com/kernels/welcome?src=https://github.com/apexid-git/apexid-labs/blob/main/notebooks/<file>.ipynb`  
Open in Colab: `https://colab.research.google.com/github/apexid-git/apexid-labs/blob/main/notebooks/<file>.ipynb`

**Everything here is fictional.** Harbourline Water, its customers, accounts and card numbers are made up; card numbers
are in a test range and can never be real cards. Use these techniques only on this sandbox and on systems you have
written permission to test.

The notebooks are built from the Python files in this repository by `make_notebooks.py`, and the spreadsheets and
offline packs by `make_files.py`; edit those, not the generated files.

© ApexID. Shared for learners on ApexID courses; not licensed for reuse or redistribution.
