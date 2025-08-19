import argparse
import json
import os
import random
from typing import List, Dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num_examples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Define a small set of intents and templated utterances/responses
    intents = {
        "greet": {
            "inputs": [
                "hello", "hi there", "hey", "good morning", "good evening", "yo"
            ],
            "responses": [
                "hello! how can i help?", "hi! what can i do for you?", "hey there, need assistance?"
            ],
        },
        "goodbye": {
            "inputs": ["bye", "goodbye", "see you", "talk later", "thanks, bye"],
            "responses": ["goodbye!", "see you soon", "take care"]
        },
        "order_status": {
            "inputs": [
                "where is my order", "track my package", "order status please", "has my order shipped"
            ],
            "responses": [
                "please share your order id", "your order is on the way", "your package will arrive tomorrow"
            ]
        },
        "cancel_order": {
            "inputs": ["cancel my order", "i want to cancel", "stop my purchase"],
            "responses": [
                "i can help cancel it, what is the order id?", "your order is now canceled"
            ],
        },
        "refund": {
            "inputs": ["i want a refund", "refund my purchase", "money back please"],
            "responses": [
                "i will start a refund request", "refund initiated, expect it in 5-7 days"
            ]
        },
        "change_address": {
            "inputs": ["change my address", "update shipping address", "new address"],
            "responses": ["sure, what is the new address?", "address updated"]
        },
        "password_reset": {
            "inputs": ["reset my password", "forgot password", "help me login"],
            "responses": ["i sent a reset link to your email", "password reset steps sent"]
        },
        "appointment_schedule": {
            "inputs": ["book an appointment", "schedule meeting", "set up a call"],
            "responses": ["what time works for you?", "appointment booked"]
        },
        "faq_shipping": {
            "inputs": ["how long is shipping", "shipping time", "delivery time"],
            "responses": ["shipping takes 3-5 business days", "standard shipping is 4 days"]
        },
        "faq_return": {
            "inputs": ["what is return policy", "can i return", "return window"],
            "responses": ["returns accepted within 30 days", "return policy is 30 days"]
        },
        "payment_issue": {
            "inputs": ["payment failed", "card not working", "charge issue"],
            "responses": ["please try another card", "we have fixed the payment issue"]
        },
        "escalate": {
            "inputs": ["talk to a human", "agent please", "escalate"],
            "responses": ["i am escalating to a human agent", "connecting you to support"]
        },
    }

    # Generate dataset
    examples: List[Dict[str, str]] = []
    intent_names = list(intents.keys())
    for _ in range(args.num_examples):
        intent = random.choice(intent_names)
        ex_in = random.choice(intents[intent]["inputs"])  # noqa: E741
        ex_resp = random.choice(intents[intent]["responses"])  # noqa: E741
        # add light perturbations
        if random.random() < 0.15:
            ex_in = ex_in + " please"
        if random.random() < 0.15:
            ex_in = ex_in + " now"
        examples.append({"text": ex_in, "intent": intent, "response": ex_resp})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)

    print(f"Wrote {len(examples)} examples to {args.out}")


if __name__ == "__main__":
    main()

