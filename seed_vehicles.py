import requests

URL = "http://127.0.0.1:5000/api/vehicles"

vehicles = [
    {
        "plate": "KL09AQ3439",
        "owner": "Arjun Nair",
        "email": "agnus.undefined@gmail.com"
    },
    {
        "plate": "TN09BC2366",
        "owner": "Rahul Kumar",
        "email": "@gmail.com"
    },
    {
        "plate": "KA01AB1234",
        "owner": "Venkat Reddy",
        "email": "venkat@gmail.com"
    },
    {
        "plate": "GA11F5371",
        "owner": "Suresh Reddy",
        "email": "suresh@gmail.com"
    },
    {
        "plate": "GA11B7547",
        "owner": "Pratap Reddy",
        "email": "pratap@gmail.com"
    }
]

for v in vehicles:
    res = requests.post(URL, json=v)
    print(res.json())