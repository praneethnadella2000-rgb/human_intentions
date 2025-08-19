import os
import time
import requests
from dash import Dash, html, dcc, Input, Output, State


SERVER_URL = os.environ.get("ROUTER_URL", "http://localhost:3001")

app = Dash(__name__)
app.layout = html.Div([
    html.H3("XNode SLLM Routing Dashboard"),
    html.Div([
        dcc.Input(id='intent-input', placeholder='type user intent...', style={'width': '60%'}),
        html.Button('Send', id='send-btn'),
    ]),
    html.Pre(id='route-output'),
    dcc.Interval(id='metric-interval', interval=2000, n_intervals=0),
    html.Pre(id='metrics-output')
])


@app.callback(Output('route-output', 'children'), Input('send-btn', 'n_clicks'), State('intent-input', 'value'))
def route(n_clicks, value):
    if not n_clicks:
        return ''
    try:
        r = requests.post(f"{SERVER_URL}/route", json={"text": value}, timeout=8)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


@app.callback(Output('metrics-output', 'children'), Input('metric-interval', 'n_intervals'))
def metrics(_):
    try:
        r = requests.get(f"{SERVER_URL}/metrics", timeout=5)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


if __name__ == '__main__':
    app.run_server(debug=True, host='0.0.0.0', port=8050)

