import plotly.express as px

def pie_chart(df, names_col, values_col=None):
    if values_col:
        fig = px.pie(df, names=names_col, values=values_col)
    else:
        fig = px.pie(df, names=names_col)
    fig.update_layout(template="plotly_dark")
    return fig

def bar_chart(df, x, y, color=None, title=None):
    fig = px.bar(df, x=x, y=y, color=color, title=title)
    fig.update_layout(template="plotly_dark")
    return fig
