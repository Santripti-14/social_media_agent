from collections import Counter


def clean(tag):

    return (
        str(tag)

        .replace("Â", "")

        .replace("\xa0", "")

        .strip()

        .lower()
    )


def analyze(tags):

    all_tags = []

    for row in tags:

        row = clean(row)

        words = row.split()

        all_tags.extend(words)

    result = Counter(
        all_tags
    ).most_common(10)

    return result