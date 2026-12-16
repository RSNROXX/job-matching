"""Generates the AI-made feedback dataset for C7 (candidate feedback + recruiter notes), seed 42."""
import random, pandas as pd
rng = random.Random(42)

people = ['the recruiter', 'the hiring manager', 'the HR team', 'the team lead', 'the interviewer', 'the panel']
process = ['the interview', 'the technical test', 'communication', 'the scheduling', 'the coding challenge',
           'the feedback I got', 'the application portal', 'the final round', 'the video interview', 'the offer process']
ADJ = {('people', 1): ['helpful', 'friendly', 'professional', 'respectful', 'supportive', 'responsive', 'kind', 'patient'],
       ('people', 0): ['rude', 'dismissive', 'unprofessional', 'unresponsive', 'arrogant', 'impatient', 'unprepared'],
       ('process', 1): ['clear', 'well organised', 'fair', 'quick', 'transparent', 'smooth', 'well structured', 'relevant'],
       ('process', 0): ['confusing', 'slow', 'disorganised', 'unfair', 'chaotic', 'stressful', 'vague', 'messy', 'pointless']}
intens = ['', '', 'very ', 'really ', 'quite ', 'extremely ', 'surprisingly ']
pos_verb = ['loved', 'really liked', 'appreciated', 'enjoyed', 'was impressed by', 'valued']
neg_verb = ['hated', 'disliked', 'was disappointed by', 'was annoyed by', 'struggled with', 'regretted']
neg_events = ['nobody replied to my emails for three weeks', 'they cancelled the interview twice',
              'I never heard back after the final round', 'the salary range was hidden until the end',
              'the interviewer was late and distracted', 'the test had nothing to do with the job',
              'they asked the same questions in four rounds', 'my questions were ignored',
              'the offer was withdrawn without explanation', 'the call kept dropping and no one helped']
pos_events = ['they answered all my questions honestly', 'I got detailed feedback within two days',
              'the interviewer explained the role in depth', 'they were flexible with my schedule',
              'the salary range was shared upfront', 'the team made me feel welcome',
              'every step was explained in advance', 'I received an offer within a week',
              'the task was relevant to the actual job', 'they followed up exactly when promised']
pos_notes = ['Candidate was well prepared and answered clearly.', 'Strong communicator, explained past projects with confidence.',
             'Solid SQL skills, solved the task quickly.', 'Very motivated, asked smart questions about the team.',
             'Great culture fit, would recommend for the next round.', 'Clear thinking under pressure, good problem solving.',
             'Excellent attitude and strong technical background.', 'Delivered a clean solution with good tests.']
neg_notes = ['Candidate seemed unprepared and struggled with basics.', 'Arrived late and did not apologise.',
             'Could not explain own CV projects in detail.', 'Very weak SQL, gave up on the second question.',
             'Dismissive towards the interviewers, poor attitude.', 'Answers were vague and off topic.',
             'Copied code from the internet without understanding it.', 'Showed no interest in the role or the team.']
free_pos = ['Great experience overall!', 'Best interview process I have had so far.', 'Thank you, I felt respected the whole time.',
            'Fast, fair and friendly.', 'Would apply again in a heartbeat.', 'Honestly a smooth process from start to finish.',
            'Not bad at all, much better than I expected.', 'I could not have asked for a better recruiter.',
            'No complaints, everything worked.', 'The process was never confusing, which I appreciated.']
free_neg = ['Waste of time.', 'Never heard back.', 'Worst hiring process ever.', 'I would not recommend applying here.',
            'Not helpful at all.', 'Felt like they did not even read my CV.', 'Ghosted after three interviews.',
            'The process was anything but fair.', 'Never again.', 'I did not enjoy a single minute of it.']

def make(label):
    kind = rng.choice(['adj', 'adj', 'neg_adj', 'verb', 'event', 'but', 'note', 'free'])
    group = rng.choice(['people', 'process'])
    a, i = rng.choice(people if group == 'people' else process), rng.choice(intens)
    A = a[0].upper() + a[1:]
    if kind == 'adj':
        t = f'{A} was {i}{rng.choice(ADJ[(group, label)])}.'
    elif kind == 'neg_adj':          # negation flips the polarity of the adjective
        adj = rng.choice(ADJ[(group, 1 - label)])
        t = f"{A} {rng.choice(['was not', 'was not', 'was never', chr(119)+'asn'+chr(39)+'t'])} {i}{adj}."
    elif kind == 'verb':
        t = f'I {rng.choice(pos_verb if label else neg_verb)} {a}.'
    elif kind == 'event':
        t = (rng.choice(pos_events) if label else rng.choice(neg_events)).capitalize() + '.'
    elif kind == 'but':              # the clause after "but" decides the overall sentiment
        first = rng.choice(ADJ[(group, 1 - label)])
        t = f'{A} was {first}, but {rng.choice(pos_events if label else neg_events)}.'
    elif kind == 'note':
        t = rng.choice(pos_notes if label else neg_notes)
    else:
        t = rng.choice(free_pos if label else free_neg)
    return t

rows, seen = [], set()
while len(rows) < 400:
    label = 1 if rng.random() < 0.62 else 0        # realistic imbalance: more positive than negative
    t = make(label)
    if t not in seen:                              # keep only unique texts
        seen.add(t)
        rows.append({'text': t, 'label': label})
df = pd.DataFrame(rows)
df.to_csv('data/raw/feedback.csv', index=False)
print(len(df), 'unique texts, positive share', round(df.label.mean(), 2))
print(df.sample(12, random_state=1).to_string())
