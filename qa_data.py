"""Simple question-and-answer data for fine-tuning, written at a small child's level.

Each fact becomes many examples: different question phrasings, two formats
(plain "Q: ... / A: ..." and story dialogue), and different names. Some facts,
phrasings and names are held out so the test measures more than memorisation:

  test_seen_new_wording : facts seen in training, asked with phrasings and names never trained on
  test_unseen_facts     : facts never shown in fine-tuning at all
"""
import random

# ---------------------------------------------------------------- facts
COLORS = [  # (thing, color, a wrong color)
    ("the sky", "blue", "green"), ("grass", "green", "blue"), ("a banana", "yellow", "red"),
    ("snow", "white", "black"), ("an apple", "red", "blue"), ("a carrot", "orange", "purple"),
    ("a strawberry", "red", "blue"), ("a lemon", "yellow", "purple"), ("the sun", "yellow", "green"),
    ("a cloud", "white", "red"), ("milk", "white", "green"), ("a frog", "green", "pink"),
    ("a leaf", "green", "blue"), ("a cherry", "red", "white"), ("chocolate", "brown", "blue"),
    ("a pumpkin", "orange", "blue"), ("a tomato", "red", "blue"), ("a pig", "pink", "blue"),
    ("an elephant", "gray", "pink"), ("a crow", "black", "yellow"), ("a polar bear", "white", "green"),
    ("a grape", "purple", "white"), ("a fire truck", "red", "green"), ("a school bus", "yellow", "purple"),
    ("the sea", "blue", "red"), ("corn", "yellow", "blue"), ("a mouse", "gray", "green"),
    ("coal", "black", "white"), ("a lime", "green", "pink"), ("a blueberry", "blue", "yellow"),
]
SOUNDS = [  # (animal, sound)
    ("a cat", "meow"), ("a dog", "woof"), ("a cow", "moo"), ("a duck", "quack"), ("a sheep", "baa"),
    ("a pig", "oink"), ("a horse", "neigh"), ("a lion", "roar"), ("an owl", "hoot"), ("a frog", "ribbit"),
    ("a snake", "hiss"), ("a bee", "buzz"), ("a mouse", "squeak"), ("a chicken", "cluck"),
    ("a rooster", "cock-a-doodle-doo"), ("a bird", "tweet"), ("a donkey", "hee-haw"), ("a wolf", "howl"),
    ("a turkey", "gobble"), ("a goat", "maa"),
]
HOMES = [  # (animals, where they live)
    ("fish", "in the water"), ("birds", "in nests"), ("bees", "in a hive"), ("bears", "in a cave"),
    ("rabbits", "in a hole"), ("spiders", "in a web"), ("ants", "in an anthill"), ("cows", "on a farm"),
    ("whales", "in the ocean"), ("frogs", "in a pond"), ("penguins", "on the ice"), ("camels", "in the desert"),
    ("monkeys", "in the jungle"), ("horses", "in a stable"), ("owls", "in a tree"), ("ducks", "on a pond"),
    ("sharks", "in the sea"), ("squirrels", "in a tree"), ("pigs", "on a farm"), ("lions", "in the grassland"),
]
FOOD = [  # (animals, food)
    ("rabbits", "carrots"), ("monkeys", "bananas"), ("cows", "grass"), ("dogs", "bones"),
    ("birds", "seeds"), ("mice", "cheese"), ("bears", "honey"), ("pandas", "bamboo"), ("squirrels", "nuts"),
    ("horses", "hay"), ("koalas", "leaves"), ("chickens", "corn"), ("owls", "mice"), ("frogs", "flies"),
    ("cats", "fish"), ("sheep", "grass"), ("goats", "grass"), ("bees", "nectar"),
]
GIVES = [  # (animals, verb, thing)
    ("bees", "make", "honey"), ("cows", "give us", "milk"), ("chickens", "give us", "eggs"),
    ("sheep", "give us", "wool"), ("spiders", "make", "webs"), ("birds", "make", "nests"),
    ("beavers", "make", "dams"), ("silkworms", "make", "silk"), ("goats", "give us", "milk"),
]
BABIES = [  # (animal, baby name)
    ("a cat", "a kitten"), ("a dog", "a puppy"), ("a cow", "a calf"), ("a sheep", "a lamb"),
    ("a duck", "a duckling"), ("a frog", "a tadpole"), ("a horse", "a foal"), ("a chicken", "a chick"),
    ("a bear", "a cub"), ("a pig", "a piglet"), ("a goat", "a kid"), ("a lion", "a cub"),
    ("a kangaroo", "a joey"), ("a swan", "a cygnet"), ("an owl", "an owlet"),
]
OPPOSITES = [
    ("hot", "cold"), ("big", "small"), ("up", "down"), ("day", "night"), ("happy", "sad"),
    ("fast", "slow"), ("wet", "dry"), ("open", "closed"), ("in", "out"), ("light", "dark"),
    ("tall", "short"), ("loud", "quiet"), ("full", "empty"), ("hard", "soft"), ("old", "new"),
    ("yes", "no"), ("good", "bad"), ("left", "right"), ("push", "pull"), ("first", "last"),
]
OPPOSITES = OPPOSITES + [(b, a) for a, b in OPPOSITES]
LEGS = [
    ("a dog", "four"), ("a bird", "two"), ("a spider", "eight"), ("a cat", "four"), ("a chicken", "two"),
    ("a horse", "four"), ("an ant", "six"), ("a cow", "four"), ("a duck", "two"), ("a bee", "six"),
    ("an octopus", "eight"), ("a snake", "no"), ("a fish", "no"), ("a person", "two"), ("a table", "four"),
]
SENSES = [  # (verb, body part)
    ("see", "your eyes"), ("hear", "your ears"), ("smell", "your nose"), ("taste", "your tongue"),
    ("walk", "your legs"), ("hold things", "your hands"), ("think", "your brain"), ("chew food", "your teeth"),
]
TOOLS = [  # (task, tool)
    ("cut paper", "scissors"), ("write", "a pencil"), ("sweep the floor", "a broom"),
    ("brush your teeth", "a toothbrush"), ("open a door", "a key"), ("stay dry in the rain", "an umbrella"),
    ("drink milk", "a cup"), ("eat soup", "a spoon"), ("wash your hands", "soap"),
    ("see in the dark", "a flashlight"), ("dig in the sand", "a shovel"), ("hit a nail", "a hammer"),
    ("comb your hair", "a comb"), ("dry your body", "a towel"), ("tell the time", "a clock"),
]
FEELS = [  # (thing, true quality, wrong quality)
    ("fire", "hot", "cold"), ("ice", "cold", "hot"), ("snow", "cold", "hot"), ("a pillow", "soft", "hard"),
    ("a rock", "hard", "soft"), ("water", "wet", "dry"), ("sugar", "sweet", "sour"), ("a lemon", "sour", "sweet"),
    ("an elephant", "big", "small"), ("an ant", "small", "big"), ("a feather", "light", "heavy"),
    ("a turtle", "slow", "fast"), ("a cheetah", "fast", "slow"), ("the sun", "hot", "cold"),
    ("candy", "sweet", "sour"), ("a giraffe", "tall", "short"),
]
MISC = [  # (question phrasings, answer, key word)
    (["How many days are in a week?", "How many days does a week have?", "Can you tell me how many days are in a week?"],
     "There are seven days in a week.", "seven"),
    (["How many wheels does a bike have?", "How many wheels are on a bike?", "Can you count the wheels on a bike?"],
     "A bike has two wheels.", "two"),
    (["How many wheels does a car have?", "How many wheels are on a car?", "Can you count the wheels on a car?"],
     "A car has four wheels.", "four"),
    (["How many eyes do you have?", "How many eyes does a person have?", "Can you count your eyes?"],
     "You have two eyes.", "two"),
    (["How many fingers are on one hand?", "How many fingers does a hand have?", "Can you count the fingers on one hand?"],
     "There are five fingers on one hand.", "five"),
    (["When can you see the moon?", "When does the moon come out?", "At what time can you see the moon?"],
     "You can see the moon at night.", "night"),
    (["When can you see the stars?", "When do the stars come out?", "At what time can you see the stars?"],
     "You can see the stars at night.", "night"),
    (["When do we eat breakfast?", "What time do we eat breakfast?", "When is breakfast?"],
     "We eat breakfast in the morning.", "morning"),
    (["When do we go to sleep?", "What time do we go to bed?", "When is bedtime?"],
     "We go to sleep at night.", "night"),
    (["What falls from the sky when it rains?", "What comes down when it rains?", "What drops from clouds when it rains?"],
     "Water falls from the sky when it rains.", "water"),
    (["Where does the sun come up?", "Where does the sun rise?", "Where do you see the sun come up?"],
     "The sun comes up in the east.", "east"),
    (["What do plants need to grow?", "What helps plants grow?", "What does a plant need to grow?"],
     "Plants need water and sun to grow.", "water"),
    (["What do you wear on your feet?", "What goes on your feet?", "What do you put on your feet?"],
     "You wear shoes on your feet.", "shoes"),
    (["What do you wear on your head?", "What goes on your head?", "What do you put on your head?"],
     "You wear a hat on your head.", "hat"),
    (["What season is the coldest?", "Which season is the coldest?", "What is the coldest season?"],
     "Winter is the coldest season.", "winter"),
    (["What season is the hottest?", "Which season is the hottest?", "What is the hottest season?"],
     "Summer is the hottest season.", "summer"),
    (["Where do you go to learn?", "Where do children go to learn?", "Where do kids learn to read?"],
     "You go to school to learn.", "school"),
    (["Who helps you when you are sick?", "Who do you see when you are sick?", "Who makes sick people better?"],
     "A doctor helps you when you are sick.", "doctor"),
    (["Who puts out fires?", "Who comes when there is a fire?", "Who stops a fire?"],
     "A firefighter puts out fires.", "firefighter"),
    (["What do you use to see far away?", "What helps you see things far away?", "How can you see the stars up close?"],
     "You use a telescope to see far away.", "telescope"),
]


def cap(s):
    return s[0].upper() + s[1:]


def no_article(s):
    for a in ("a ", "an ", "the "):
        if s.startswith(a):
            return s[len(a):]
    return s


# Each category: (facts, train phrasings, held-out phrasings, answer fn, key fn)
# A phrasing is a function fact -> (question, answer, key) so yes/no questions can change the answer.
def _q(fmt):
    return lambda f, ans, key: (fmt(f), ans(f), key(f))


def color_yes(f, ans, key):
    return f"Is {f[0]} {f[1]}?", f"Yes, {f[0]} is {f[1]}.", "yes"


def color_no(f, ans, key):
    return f"Is {f[0]} {f[2]}?", f"No, {f[0]} is {f[1]}.", "no"


def feel_choice(f, ans, key, flip=False):
    a, b = (f[2], f[1]) if flip else (f[1], f[2])
    return f"Is {f[0]} {a} or {b}?", ans(f), key(f)


CATEGORIES = {
    "color": (COLORS,
              [_q(lambda f: f"What color is {f[0]}?"), _q(lambda f: f"What is the color of {f[0]}?"),
               _q(lambda f: f"Do you know what color {f[0]} is?"), color_yes, color_no],
              [_q(lambda f: f"Can you tell me the color of {f[0]}?"), _q(lambda f: f"Which color is {f[0]}?")],
              lambda f: f"{cap(f[0])} is {f[1]}.", lambda f: f[1]),
    "sound": (SOUNDS,
              [_q(lambda f: f"What does {f[0]} say?"), _q(lambda f: f"What sound does {f[0]} make?"),
               _q(lambda f: f"What noise does {f[0]} make?")],
              [_q(lambda f: f"How does {f[0]} talk?"), _q(lambda f: f"What does {f[0]} say when it talks?")],
              lambda f: f"{cap(f[0])} says {f[1]}.", lambda f: f[1]),
    "home": (HOMES,
             [_q(lambda f: f"Where do {f[0]} live?"), _q(lambda f: f"Where do {f[0]} stay?"),
              _q(lambda f: f"Do you know where {f[0]} live?")],
             [_q(lambda f: f"Where can you find {f[0]}?"), _q(lambda f: f"Where is the home of {f[0]}?")],
             lambda f: f"{cap(f[0])} live {f[1]}.", lambda f: f[1].split()[-1]),
    "food": (FOOD,
             [_q(lambda f: f"What do {f[0]} eat?"), _q(lambda f: f"What do {f[0]} like to eat?"),
              _q(lambda f: f"What food do {f[0]} eat?")],
             [_q(lambda f: f"What is the favorite food of {f[0]}?"), _q(lambda f: f"What do {f[0]} have for dinner?")],
             lambda f: f"{cap(f[0])} eat {f[2] if len(f) > 2 else f[1]}.", lambda f: f[1]),
    "gives": (GIVES,
              [_q(lambda f: f"What do {f[0]} make?"), _q(lambda f: f"What do we get from {f[0]}?"),
               _q(lambda f: f"What can {f[0]} make?")],
              [_q(lambda f: f"What comes from {f[0]}?"), _q(lambda f: f"What do {f[0]} give us?")],
              lambda f: f"{cap(f[0])} {f[1]} {f[2]}.", lambda f: f[2]),
    "baby": (BABIES,
             [_q(lambda f: f"What is a baby {no_article(f[0])} called?"),
              _q(lambda f: f"What do you call a baby {no_article(f[0])}?"),
              _q(lambda f: f"What is the name for a baby {no_article(f[0])}?")],
             [_q(lambda f: f"What is a little baby {no_article(f[0])}?"),
              _q(lambda f: f"When {f[0]} has a baby, what is it called?")],
             lambda f: f"A baby {no_article(f[0])} is called {f[1]}.", lambda f: no_article(f[1])),
    "opposite": (OPPOSITES,
                 [_q(lambda f: f"What is the opposite of {f[0]}?"),
                  _q(lambda f: f"What is the opposite of the word {f[0]}?"),
                  _q(lambda f: f"Do you know the opposite of {f[0]}?")],
                 [_q(lambda f: f"What word means the opposite of {f[0]}?"),
                  _q(lambda f: f"Can you tell me the opposite of {f[0]}?")],
                 lambda f: f"The opposite of {f[0]} is {f[1]}.", lambda f: f[1]),
    "legs": (LEGS,
             [_q(lambda f: f"How many legs does {f[0]} have?"), _q(lambda f: f"How many legs has {f[0]} got?"),
              _q(lambda f: f"Do you know how many legs {f[0]} has?")],
             [_q(lambda f: f"Can you count the legs on {f[0]}?"), _q(lambda f: f"How many legs are on {f[0]}?")],
             lambda f: f"{cap(f[0])} has {f[1]} legs.", lambda f: f[1]),
    "sense": (SENSES,
              [_q(lambda f: f"What do you {f[0]} with?"), _q(lambda f: f"Which part of you do you use to {f[0]}?"),
               _q(lambda f: f"What part of your body helps you {f[0]}?")],
              [_q(lambda f: f"How do you {f[0]}?"), _q(lambda f: f"What do you use to {f[0]}?")],
              lambda f: f"You {f[0]} with {f[1]}.", lambda f: f[1].split()[-1]),
    "tool": (TOOLS,
             [_q(lambda f: f"What do you use to {f[0]}?"), _q(lambda f: f"What can you use to {f[0]}?"),
              _q(lambda f: f"What do you need to {f[0]}?")],
             [_q(lambda f: f"What helps you {f[0]}?"), _q(lambda f: f"How can you {f[0]}?")],
             lambda f: f"You use {f[1]} to {f[0]}.", lambda f: no_article(f[1])),
    "feel": (FEELS,
             [lambda f, a, k: feel_choice(f, a, k), lambda f, a, k: feel_choice(f, a, k, flip=True),
              _q(lambda f: f"What is {f[0]} like, {f[1]} or {f[2]}?")],
             [_q(lambda f: f"Tell me, is {f[0]} {f[2]} or {f[1]}?"),
              _q(lambda f: f"Would you say {f[0]} is {f[1]} or {f[2]}?")],
             lambda f: f"{cap(f[0])} is {f[1]}.", lambda f: f[1]),
    "misc": (MISC,
             [lambda f, a, k: (f[0][0], f[1], f[2]), lambda f, a, k: (f[0][1], f[1], f[2])],
             [lambda f, a, k: (f[0][2], f[1], f[2])],
             lambda f: f[1], lambda f: f[2]),
}

TRAIN_NAMES = ["Lily", "Tom", "Ben", "Sue", "Max", "Anna", "Sam", "Mia", "Tim", "Lucy", "Jack", "Ella"]
TEST_NAMES = ["Zoe", "Leo", "Rosa", "Finn"]
TRAIN_ASKED = ["Mom", "Dad", "Grandma", "the teacher"]
TEST_ASKED = ["Grandpa", "Aunt Kim"]


def split_facts(seed=0, held_out=0.15):
    rng = random.Random(seed)
    train, unseen = {}, {}
    for name, (facts, *_rest) in CATEGORIES.items():
        idx = list(range(len(facts)))
        rng.shuffle(idx)
        k = max(1, round(len(facts) * held_out))
        unseen[name] = sorted(idx[:k])
        train[name] = sorted(idx[k:])
    return train, unseen


def plain(q, a):
    return f"Q: {q}\nA:", f" {a}"


def story(q, a, name, asked):
    return f'{name} asked {asked}, "{q}"\n{cap(asked)} said, "', f'{a}"'


def render(q, a, rng, names, asked):
    if rng.random() < 0.5:
        return plain(q, a)
    return story(q, a, rng.choice(names), rng.choice(asked))


def sample_train(rng, train_idx):
    """One random training example: (prompt, completion)."""
    cat = rng.choice(list(CATEGORIES))
    facts, phr, _held, ans, key = CATEGORIES[cat]
    f = facts[rng.choice(train_idx[cat])]
    q, a, _k = rng.choice(phr)(f, ans, key)
    return render(q, a, rng, TRAIN_NAMES, TRAIN_ASKED)


def test_sets(seed=0):
    """Returns {set_name: [(prompt, completion, key, category)]} covering both formats."""
    train_idx, unseen_idx = split_facts(seed)
    sets = {"seen_new_wording": [], "unseen_facts": []}
    rng = random.Random(seed + 1)
    for cat, (facts, phr, held, ans, key) in CATEGORIES.items():
        for i in train_idx[cat]:
            q, a, k = rng.choice(held)(facts[i], ans, key)
            for p, c in (plain(q, a), story(q, a, rng.choice(TEST_NAMES), rng.choice(TEST_ASKED))):
                sets["seen_new_wording"].append((p, c, k, cat))
        for i in unseen_idx[cat]:
            q, a, k = phr[0](facts[i], ans, key)       # most basic wording, so only the fact is new
            for p, c in (plain(q, a), story(q, a, rng.choice(TEST_NAMES), rng.choice(TEST_ASKED))):
                sets["unseen_facts"].append((p, c, k, cat))
    return sets


if __name__ == "__main__":
    tr, un = split_facts()
    print("facts: train", sum(map(len, tr.values())), " never-seen", sum(map(len, un.values())))
    rng = random.Random(0)
    for _ in range(6):
        p, c = sample_train(rng, tr)
        print(repr(p + c))
    s = test_sets()
    print({k: len(v) for k, v in s.items()})
    print("unseen facts:", sorted({(x[0].split('\n')[0]) for x in s["unseen_facts"] if x[0].startswith("Q:")}))
