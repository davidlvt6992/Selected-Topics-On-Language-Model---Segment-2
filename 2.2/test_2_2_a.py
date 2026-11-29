#!/usr/bin/env python3
import importlib.util
import sys
from pathlib import Path

LAB_PATH = Path(__file__).resolve().parent / "lab-2-2-a-data-selection.py"

CLEAN_STORY_A = (
    "Once upon a time there was a little girl named Mia who lived in a small house "
    "near the river. Every morning she went outside to look at the flowers in the "
    "garden and to say hello to the birds. One day she found a shiny red ball under "
    "the big tree and she was very happy. She took the ball to her mom and asked if "
    "she could keep it. Her mom smiled and said yes, and they played together in the "
    "sun until it was time for dinner."
)

CLEAN_STORY_B = (
    "Tom and Ben were brothers and they liked to build things with wooden blocks. "
    "On a rainy day they made a tall tower in the living room and it was almost as "
    "tall as the table. Ben wanted to add one more block on the top but the tower "
    "began to shake and then it fell down on the floor with a loud noise. Tom was "
    "sad for a moment, but then he laughed and said they could build it again. So "
    "they started over and made an even better tower."
)

CLEAN_STORY_C = (
    "Lily had a small brown dog named Spot and they went to the park every afternoon. "
    "Spot liked to run after the ducks near the water but he never caught any of them. "
    "One day a boy on a bike dropped his hat on the grass and Spot picked it up with "
    "his mouth. Lily called the boy and gave the hat back to him, and the boy said "
    "thank you very much. Then they all sat on a bench and watched the clouds go by "
    "in the blue sky."
)

CLEAN_STORY_D = (
    "Anna wanted to bake a cake for her father because it was his birthday on Sunday. "
    "She asked her grandmother to help her and together they mixed the flour and the "
    "eggs and the sugar in a big bowl. The kitchen smelled very sweet while the cake "
    "was in the oven and Anna waited by the door. When her father came home he was so "
    "surprised that he gave her a big hug. They ate the cake together and everyone "
    "said it was the best cake they had ever tasted."
)

BOILERPLATE_JUNK = (
    "Home | About | Contact | Login | Sign up | Subscribe | Privacy policy | Terms of service\n"
    "Cookie settings Privacy policy Terms of service Contact us Subscribe Newsletter.\n"
    "Advertisement Skip to main content Navigation menu Search Login Sign up Share this page.\n"
    "Footer links: contact, accessibility, terms, sitemap, newsletter, advertising."
)

SPAM_JUNK = (
    "BUY NOW! LIMITED TIME OFFER! CLICK HERE FOR THE BEST DEALS ONLINE!\n"
    "BUY NOW! LIMITED TIME OFFER! CLICK HERE FOR THE BEST DEALS ONLINE!\n"
    "FREE SHIPPING ON ALL ORDERS OVER $25! ORDER TODAY! DISCOUNT CODE SAVE50!"
)

GIBBERISH_JUNK = (
    "zxqv wkjhg tmrplq xzbvnn kqqrrt asdfqwer zxcvhjkl uiopmnbv tyuighjk qvzx " * 8
)

MARKUP_JUNK = (
    "Home | About | Contact | Login | Sign up | Subscribe | Privacy policy | Terms of service\n"
    '<div class="story-body">\n<p>' + CLEAN_STORY_A + "</p>\n</div>"
)

DUMMY_POOL = [
    CLEAN_STORY_A,
    BOILERPLATE_JUNK,
    CLEAN_STORY_B,
    CLEAN_STORY_A,
    SPAM_JUNK,
    CLEAN_STORY_C,
    GIBBERISH_JUNK,
    CLEAN_STORY_B[: len(CLEAN_STORY_B) // 3],
    MARKUP_JUNK,
    CLEAN_STORY_D,
    CLEAN_STORY_D + "\n\n" + CLEAN_STORY_D[:80],
    BOILERPLATE_JUNK,
]


def load_lab():
    spec = importlib.util.spec_from_file_location("lab", LAB_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lab"] = module
    spec.loader.exec_module(module)
    return module


def check(name, got_fn, expected, compare=None):
    """Run got_fn(), compare against expected, print a PASS/FAIL line."""
    try:
        got = got_fn()
    except NotImplementedError:
        print(f"  [FAIL] {name}\n         not implemented yet")
        return False
    except Exception as error:
        print(f"  [FAIL] {name}\n         raised {type(error).__name__}: {error}")
        return False
    ok = compare(got, expected) if compare else got == expected
    if ok:
        print(f"  [PASS] {name}")
    else:
        print(
            f"  [FAIL] {name}\n         expected {expected!r}\n         got      {got!r}"
        )
    return ok


def check_raises(name, fn, exc_type, message_substring):
    try:
        fn()
    except exc_type as error:
        if message_substring in str(error):
            print(f"  [PASS] {name}")
            return True
        print(
            f"  [FAIL] {name}\n         expected message containing {message_substring!r}\n         got      {str(error)!r}"
        )
        return False
    except Exception as error:
        print(
            f"  [FAIL] {name}\n         expected {exc_type.__name__}, got {type(error).__name__}: {error}"
        )
        return False
    print(f"  [FAIL] {name}\n         expected {exc_type.__name__}, nothing raised")
    return False


def check_cleaning_function(clean_fn, label):
    """Structural checks that any cleaning strategy has to satisfy."""
    pool = list(DUMMY_POOL)
    results = [
        check(
            f"Test that {label} returns a list of strings",
            lambda: (
                isinstance(clean_fn(list(pool)), list)
                and all(isinstance(text, str) for text in clean_fn(list(pool)))
            ),
            True,
        ),
        check(
            f"Test that {label} keeps at least one document of the test pool",
            lambda: len(clean_fn(list(pool))) > 0,
            True,
        ),
        check(
            f"Test that {label} returns at most as many documents as it got",
            lambda: len(clean_fn(list(pool))) <= len(pool),
            True,
        ),
        check(
            f"Test that {label} does not modify the input list",
            lambda: (clean_fn(pool), pool == DUMMY_POOL)[1],
            True,
        ),
        check(
            f"Test that {label} returns the same output when called twice on the same input",
            lambda: clean_fn(list(pool)) == clean_fn(list(pool)),
            True,
        ),
        check(
            f"Test that {label} removes at least one document from a test pool that holds junk and duplicates",
            lambda: len(clean_fn(list(pool))) < len(pool),
            True,
        ),
        check(
            f"Test that {label} returns [] for an empty input list",
            lambda: clean_fn([]),
            [],
        ),
    ]
    return results


def todo_2(lab):
    """TODO 2: three cleaning strategies"""
    results = []
    for name in ["clean_strategy_one", "clean_strategy_two", "clean_strategy_three"]:
        results.extend(check_cleaning_function(getattr(lab, name), name))
    return results


def todo_4(lab):
    """TODO 4: the final cleaning strategy"""
    return check_cleaning_function(lab.clean_final_strategy, "clean_final_strategy")


TODOS = {
    2: ("three cleaning strategies", todo_2),
    4: ("the final cleaning strategy", todo_4),
}


def main():
    requested = sys.argv[1:]
    numbers = [int(n) for n in requested] if requested else sorted(TODOS)
    lab = load_lab()
    passed = total = 0
    for number in numbers:
        title, runner = TODOS[number]
        print(f"TODO {number}: {title}")
        results = runner(lab)
        passed += sum(results)
        total += len(results)
        print()
    print(f"{passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
