from time import sleep
import csv 
from kafka import KafkaProducer
import json

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda x: json.dumps(x).encode('utf-8')
)

# ✅ Ouvre le fichier en UTF-8 pour éviter UnicodeDecodeError
with open('twitter_validation.csv', 'r', encoding='utf-8', errors='ignore') as file_obj:
    reader_obj = csv.reader(file_obj)
    for data in reader_obj:
        producer.send('numtest', value=data)
        sleep(3)
