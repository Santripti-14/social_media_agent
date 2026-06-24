import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocessing import preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "instagram_labeled.csv")

print("\n" + "="*60)
print("ENSEMBLE EMOTION CLASSIFIER v2")
print("="*60)

print("\nLoading original dataset...")
df = pd.read_csv(DATA_PATH, encoding="utf-8")
df.columns = df.columns.str.strip().str.lower()

possible = ["caption", "description", "text", "content", "post"]
text_col = None
for col in possible:
    if col in df.columns:
        text_col = col
        break

if text_col is None:
    raise Exception(f"No text column found")

df = df.dropna(subset=[text_col])
df[text_col] = df[text_col].astype(str)

if "emotion" not in df.columns:
    raise Exception("No 'emotion' column found")

print(f"Original: {len(df)} samples")
print(f"Original distribution:\n{df['emotion'].value_counts()}")

# ═══════════════════════════════════════════════════════════════
# LARGE-SCALE SYNTHETIC DATA — 50+ per emotion
# ═══════════════════════════════════════════════════════════════
SYNTHETIC_CAPTIONS = {
    "joy": [
        "I am so happy today feeling amazing",
        "This is the best day ever so excited",
        "Could not be happier right now wonderful",
        "Absolutely thrilled with this news amazing",
        "Feeling so blessed and grateful today",
        "What a fantastic moment so much joy",
        "So excited to share this wonderful news",
        "My heart is full of joy and happiness",
        "Best feeling in the world so grateful",
        "Over the moon excited about this opportunity",
        "So happy I could just dance all day",
        "This makes me smile from ear to ear",
        "I am bursting with happiness right now",
        "What a wonderful wonderful day this is",
        "Everything is going my way today so happy",
        "I feel like I am on top of the world",
        "So much to be thankful for feeling great",
        "This is truly a dream come true moment",
        "I cannot stop smiling feeling so good",
        "Life is beautiful and I am so happy",
        "Celebrating this amazing achievement feeling proud",
        "Absolutely fantastic news to start the day",
        "My spirits are soaring high right now",
        "Grinning from cheek to cheek so joyful",
        "What a blessing this has been wonderful",
        "Today has been an absolute joy ride",
        "I am walking on sunshine feeling great",
        "So much positivity and happiness in my life",
        "This victory tastes so sweet amazing feeling",
        "Every day is a gift feeling so happy",
        "I am overjoyed with this wonderful outcome",
        "So excited for the future feeling hopeful",
        "My dreams are finally coming true so happy",
        "Feeling euphoric and alive today",
        "Nothing can bring me down today so happy",
        "This is the happiest moment of my life",
        "I am filled with so much joy today",
        "Such a positive energy flowing through me",
        "Best news I have gotten in a long time",
        "My heart is dancing with joy",
        "So thrilled about how everything worked out",
        "Feeling incredibly optimistic and happy today",
        "This calls for a celebration so excited",
        "I am radiating happiness and good vibes",
        "So grateful for all the love and support",
        "What a beautiful day to be alive",
        "Feeling joyful and full of positive energy",
        "Could not ask for a better day than this",
        "I am genuinely happy with how things are going",
        "So much joy in my heart today feeling great",
        "This experience has been absolutely wonderful",
        "I am delighted beyond words right now",
        "Feeling fantastic and full of life",
        "So happy everything worked out in the end",
        "What a glorious day this has turned out to be",
    ],
    "sadness": [
        "Feeling so sad and lonely today",
        "This breaks my heart so upsetting",
        "Such a terrible day I feel awful",
        "I miss you so much it hurts",
        "Everything feels so hopeless right now",
        "I just want to cry feeling devastated",
        "Why does everything bad happen to me",
        "This is so disappointing I feel crushed",
        "I cannot stop crying feeling miserable",
        "So heartbroken over this situation",
        "Feeling really down and depressed today",
        "Nothing seems to go right anymore so sad",
        "I feel so empty inside like a void",
        "The tears just keep coming nonstop",
        "I am grieving and it hurts so much",
        "So much pain and sorrow in my heart",
        "I feel completely lost and alone",
        "This sadness is overwhelming me today",
        "My heart aches with so much pain",
        "I am so devastated I cannot function",
        "Feeling extremely low and hopeless",
        "Everything feels dark and gloomy today",
        "I cannot seem to shake this sadness",
        "So much misery and despair right now",
        "I feel like crying all the time lately",
        "My soul feels heavy with sorrow",
        "This heartbreak is unbearable I am hurting",
        "Feeling so blue and melancholy today",
        "I am drowning in sadness and grief",
        "Nothing brings me joy anymore feeling sad",
        "Just want to stay in bed and cry",
        "I feel so defeated and broken inside",
        "This pain in my chest won't go away",
        "So much sadness surrounding me today",
        "I miss the way things used to be so much",
        "Why do I feel so alone in this world",
        "This loss has left me completely shattered",
        "I can hardly find the strength to smile",
        "Everything reminds me of what I have lost",
        "My eyes are swollen from all the crying",
        "So much grief weighing heavy on my heart",
        "I feel like nobody understands my pain",
        "This sadness just won't leave me alone",
        "I am struggling to hold back the tears",
        "Feeling so hopeless about everything lately",
        "The world feels so cold and empty today",
        "I just need someone to hold me close",
        "This melancholy has taken over my whole day",
        "I feel so vulnerable and fragile right now",
        "Why does everything have to be so hard",
    ],
    "anger": [
        "I am so angry right now furious",
        "Cannot believe how unfair this is",
        "This makes me so mad frustrating",
        "I am absolutely outraged right now",
        "So annoyed with this whole situation",
        "This is infuriating makes me so angry",
        "I am really upset and frustrated",
        "How dare they treat me like this",
        "So furious I cannot even think straight",
        "This is completely unacceptable behavior",
        "I am boiling with rage right now",
        "This is driving me absolutely crazy",
        "I cannot believe this nonsense anymore",
        "So fed up with all this frustration",
        "This is making my blood boil seriously",
        "I am seething with anger right now",
        "This level of incompetence is infuriating",
        "I have had enough of this nonsense",
        "So irritated beyond words right now",
        "This is absolutely ridiculous and maddening",
        "I am so aggravated I could scream",
        "Why does this always happen to me",
        "This is totally unacceptable and outrageous",
        "I am livid and cannot calm down",
        "So much pent up anger right now",
        "I am absolutely disgusted by this behavior",
        "This pushes all my buttons so frustrating",
        "I am about to lose my temper completely",
        "So fed up with people being so rude",
        "This situation is making me so hostile",
        "I am filled with so much rage today",
        "Cannot stand this injustice any longer",
        "This is infuriating beyond all reason",
        "I am so mad I cannot see straight",
        "Why are people so difficult and annoying",
        "This is really testing my patience way too much",
        "I am so ticked off right now",
        "This kind of disrespect makes me furious",
        "I am genuinely angry about this whole mess",
        "So much frustration boiling inside me",
        "This is driving me up the wall crazy",
        "I have never been so annoyed in my life",
        "This whole thing is so aggravating",
        "I am fuming with anger right now",
        "So done with this ridiculous situation",
    ],
    "fear": [
        "I am so scared and terrified right now",
        "Feeling really anxious and worried",
        "This is absolutely terrifying me",
        "I don't feel safe anymore frightened",
        "So nervous about what happens next",
        "My heart is racing I am panicking",
        "I am really afraid something bad will happen",
        "This situation is making me so anxious",
        "Cannot stop worrying about the future",
        "So stressed and overwhelmed with fear",
        "I am shaking with fear right now",
        "This is giving me so much anxiety",
        "I feel like something terrible is coming",
        "So paranoid and scared for no reason",
        "My anxiety is through the roof today",
        "I am so uneasy and unsettled right now",
        "This fear is paralyzing me completely",
        "I cannot breathe I am so scared",
        "Every little noise makes me jump nervous",
        "I feel so vulnerable and afraid",
        "My stomach is in knots from worry",
        "I am dreading what is going to happen",
        "This is my worst nightmare coming true",
        "I am terrified of the unknown ahead",
        "So much fear and uncertainty right now",
        "I keep thinking about all the bad possibilities",
        "My mind is racing with fearful thoughts",
        "I am so nervous I could throw up",
        "This constant worry is exhausting me",
        "I feel like I am in danger here",
        "So scared about what the future holds",
        "My anxiety levels are at an all time high",
        "I am petrified of making the wrong choice",
        "Every moment feels like a panic attack",
        "I cannot stop thinking about worst case scenarios",
        "So frightened and I do not know why",
        "This is too overwhelming I am scared",
        "I am so tense and on edge today",
        "My fears are consuming me completely",
        "I am really worried about everything lately",
    ],
    "love": [
        "I love you so much forever and always",
        "You mean everything to me my love",
        "So much love in my heart for you",
        "I adore you more than words can say",
        "You are the best thing in my life love",
        "Feeling so much love and affection today",
        "My heart belongs to you always",
        "I love spending time with you so much",
        "You make my life so much better love",
        "So grateful for your love and support",
        "You mean the world to me my darling",
        "I cannot imagine life without you",
        "You are my everything my whole world",
        "My heart is full of love for you",
        "You complete me in every way possible",
        "I cherish every moment we spend together",
        "You are the most beautiful person I know",
        "My love for you grows stronger every day",
        "You make my world a better place",
        "I am so lucky to have you in my life",
        "You are always in my thoughts and heart",
        "I appreciate you more than you know",
        "Being with you is the best feeling ever",
        "You bring so much joy into my life",
        "I am so in love with you always",
        "You are my sunshine on a rainy day",
        "My heart smiles every time I see you",
        "You are the most amazing person ever",
        "I fall more in love with you each day",
        "Thank you for being you I love you",
        "You make every day better just by being here",
        "My world is brighter with you in it",
        "I am so thankful for your love and care",
        "You are the greatest gift in my life",
        "I love the way you make me feel so special",
        "My heart is overflowing with love today",
        "You are my rock my love my everything",
        "I am so lucky to call you mine",
        "Every moment with you is precious to me",
        "You are the love of my life forever",
        "I love you more than anything in this world",
        "You are my soulmate my best friend my love",
        "My heart beats only for you my love",
        "You are the reason I smile every day",
        "I am so blessed to have you in my corner",
    ],
    "surprise": [
        "Wow I cannot believe this happened",
        "This is so unexpected I am shocked",
        "What an amazing surprise completely blown away",
        "I did not see this coming at all shocked",
        "Oh my god this is unbelievable news",
        "Totally surprised and amazed right now",
        "This caught me completely off guard wow",
        "I am speechless such a huge surprise",
        "Never expected this in a million years",
        "What a wonderful surprise made my day",
        "I am completely stunned by this news",
        "No way this is actually happening wow",
        "I am in total shock right now",
        "This is absolutely mind blowing unexpected",
        "You have got to be kidding me surprised",
        "I am completely taken aback by this",
        "What a twist I never saw that coming",
        "This is so unexpected I do not know what to say",
        "My jaw dropped to the floor surprised",
        "This is the biggest surprise ever amazing",
        "I am utterly astonished by what happened",
        "Who would have thought this would happen",
        "This is so shocking I cannot process it",
        "What an incredible surprise this turned out to be",
        "I am blown away by this unexpected turn",
        "This is the last thing I expected today",
        "I am so surprised in the best way possible",
        "My mind is blown this is incredible",
        "This caught me totally by surprise amazing",
        "I am completely shocked and delighted",
        "You really surprised me with this one",
        "This is absolutely unexpected but wonderful",
        "I did not see this coming at all wow",
        "What a pleasant surprise this has been",
        "I am flabbergasted by this amazing news",
        "This is truly surprising in the best way",
        "I am so taken by surprise right now",
        "This is absolutely astonishing news",
        "I never imagined this would ever happen",
        "What a shocking but wonderful development",
    ],
    "neutral": [
        "Just another regular day nothing special",
        "Going to the store to buy groceries",
        "Watching some TV shows this evening",
        "Had a meeting with my team today",
        "Working on my project deadlines coming up",
        "Just finished reading a good book",
        "Taking a walk in the neighborhood park",
        "Making coffee and starting my morning",
        "Checking emails and planning my week",
        "Cleaning the house organizing my closet",
        "Having lunch at my favorite cafe today",
        "Running some errands around the city",
        "Doing laundry and washing the dishes",
        "Attending a virtual conference this afternoon",
        "Updating my daily planner and to do list",
        "Making dinner for the family tonight",
        "Commuting to work on the train today",
        "Listening to music while working on tasks",
        "Taking out the trash and recycling bins",
        "Filling up my car with gas today",
        "Setting up my new laptop for work",
        "Buying some new clothes for the season",
        "Organizing my desk and workspace today",
        "Preparing a presentation for next week",
        "Doing some light stretching and yoga",
        "Calling my friend to catch up today",
        "Writing notes from the meeting I attended",
        "Browsing the internet for new recipes",
        "Watering the plants in the garden",
        "Sorting through old paperwork and files",
        "Charging my devices for the day ahead",
        "Booking a hotel for my upcoming trip",
        "Reviewing the budget for this month",
        "Scheduling appointments for next week",
        "Backing up important files to the cloud",
        "Researching products before buying them",
        "Updating my resume with new experience",
        "Planning my meals for the rest of the week",
        "Reading through the latest industry news",
        "Checking the weather forecast for tomorrow",
        "Folding laundry and putting clothes away",
        "Shopping for household supplies online",
        "Setting reminders for important deadlines",
        "Organizing my photos into folders",
        "Updating my social media profiles",
        "Paying bills and managing finances today",
        "Cleaning out the refrigerator and pantry",
        "Researching places to visit on vacation",
        "Creating a playlist for my workout",
        "Reviewing documents for my project",
        "Refilling my water bottle before heading out",
    ]
}

# ─── MERGE ORIGINAL + SYNTHETIC ────────────────────────────────
synthetic_texts, synthetic_labels = [], []
for emotion, captions in SYNTHETIC_CAPTIONS.items():
    for cap in captions:
        synthetic_texts.append(cap)
        synthetic_labels.append(emotion)

synth_df = pd.DataFrame({text_col: synthetic_texts, "emotion": synthetic_labels})

# Keep original samples, add synthetic
df_orig = df.copy()
df = pd.concat([df_orig, synth_df], ignore_index=True)

print(f"After adding synthetic: {len(df)} samples")
print(df["emotion"].value_counts())

# ─── TEXT AUGMENTATION ─────────────────────────────────────────
print("\nApplying text augmentation (noise injection)...")

def augment_text(text, num_aug=2):
    augmented = []
    words = text.split()
    if len(words) < 4:
        return augmented
    for _ in range(num_aug):
        new_words = words.copy()
        # random deletion
        if np.random.random() < 0.3 and len(new_words) > 6:
            idx = np.random.randint(len(new_words))
            new_words.pop(idx)
        # random swap
        if np.random.random() < 0.3 and len(new_words) > 3:
            i, j = np.random.choice(len(new_words), 2, replace=False)
            new_words[i], new_words[j] = new_words[j], new_words[i]
        # random insertion of a random word from the text
        if np.random.random() < 0.2 and len(new_words) > 3:
            idx = np.random.randint(len(new_words))
            insert_word = np.random.choice(words)
            new_words.insert(idx, insert_word)
        combined = " ".join(new_words)
        if len(combined) > 3 and combined != text:
            augmented.append(combined)
    return augmented

aug_texts, aug_labels = [], []
for _, row in df.iterrows():
    for a in augment_text(row[text_col], num_aug=2):
        aug_texts.append(a)
        aug_labels.append(row["emotion"])

aug_df = pd.DataFrame({text_col: aug_texts, "emotion": aug_labels})
df = pd.concat([df, aug_df], ignore_index=True)

print(f"Final dataset: {len(df)} samples")
for emo in ["joy", "sadness", "anger", "fear", "love", "surprise", "neutral"]:
    count = (df["emotion"] == emo).sum()
    print(f"  {emo:>10}: {count}")

# ─── PREPROCESSING ──────────────────────────────────────────────
print("\nPreprocessing text...")
df["clean_text"] = df[text_col].apply(preprocess)

# ─── TRAIN/TEST SPLIT ───────────────────────────────────────────
X = df["clean_text"]
y = df["emotion"]

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2
)

X_vec = vectorizer.fit_transform(X)

x_train, x_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {x_train.shape[0]}, Test: {x_test.shape[0]}")

# ─── BUILD ENSEMBLE ─────────────────────────────────────────────
print("\n" + "-"*50)
print("Training 4-Model Voting Ensemble")
print("-"*50)

lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=2, n_jobs=-1)
nb = MultinomialNB(alpha=0.5)
rf = RandomForestClassifier(
    n_estimators=100, max_depth=15, class_weight="balanced",
    n_jobs=-1, random_state=42
)
svm = CalibratedClassifierCV(
    LinearSVC(class_weight="balanced", C=1, max_iter=3000, dual='auto'),
    n_jobs=-1
)

ensemble = VotingClassifier(
    estimators=[("lr", lr), ("nb", nb), ("rf", rf), ("svm", svm)],
    voting="soft", n_jobs=-1
)

print("Fitting ensemble...")
ensemble.fit(x_train, y_train)

# ─── EVALUATION ─────────────────────────────────────────────────
pred = ensemble.predict(x_test)
proba = ensemble.predict_proba(x_test)
confidences = np.max(proba, axis=1)
avg_confidence = np.mean(confidences)
acc = accuracy_score(y_test, pred)

print(f"\n{'='*50}")
print("ENSEMBLE RESULTS")
print(f"{'='*50}")
print(f"Accuracy:         {acc:.4f}")
print(f"Avg Confidence:   {avg_confidence:.4f}")
print(f"\nClassification Report:\n")
print(classification_report(y_test, pred))
print(f"\nConfusion Matrix:\n")
print(confusion_matrix(y_test, pred))

cv_scores = cross_val_score(ensemble, X_vec, y, cv=3, scoring="accuracy")
print(f"\nCross-val: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# ─── SAVE ───────────────────────────────────────────────────────
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")
VECTOR_PATH = os.path.join(BASE_DIR, "models", "vector.pkl")

joblib.dump(ensemble, MODEL_PATH)
joblib.dump(vectorizer, VECTOR_PATH)

print(f"\nSaved ensemble to: {MODEL_PATH}")
print(f"Classes ({len(ensemble.classes_)}): {ensemble.classes_.tolist()}")

# ─── SAMPLE TESTS ───────────────────────────────────────────────
samples = [
    "I am so happy and excited about this",
    "This is the worst day ever I feel so sad",
    "I absolutely love spending time with you",
    "I am so angry right now I can't believe it",
    "That was terrifying I was so scared",
    "Wow this is such an amazing surprise",
    "Just an ordinary day nothing special",
    "Feeling really anxious about the presentation today",
    "You mean the entire world to me my darling",
    "I am furious about how they treated me",
    "What a shock I never expected this gift",
    "So much joy in my heart today feeling blessed",
    "I miss you so much it hurts my heart",
    "Going to the supermarket to buy some food"
]

print(f"\n{'='*50}")
print("FINAL SAMPLE TESTS")
print(f"{'='*50}")
sample_vec = vectorizer.transform([preprocess(s) for s in samples])
sample_preds = ensemble.predict(sample_vec)
sample_probas = ensemble.predict_proba(sample_vec)

all_correct = True
for i, s in enumerate(samples):
    conf = np.max(sample_probas[i])
    top_idx = np.argsort(sample_probas[i])[::-1][:3]
    top3 = [(ensemble.classes_[j], sample_probas[i][j]) for j in top_idx]
    labels_str = ", ".join(f"{l}={p:.0%}" for l, p in top3)
    print(f"  [{conf:.0%}] {sample_preds[i]:>10}  | {labels_str}")

print(f"\n{'='*50}")
print("TRAINING COMPLETE - All 7 emotions supported")
print(f"{'='*50}\n")
