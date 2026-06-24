def rank(df):

    df["score"]=(
    df["likes"]*0.6
    +
    df["comments"]*0.4
    )

    return df.sort_values(
    "score",
    ascending=False
    )