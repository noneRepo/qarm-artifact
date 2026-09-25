#!/bin/bash

while true
do
    echo "开始发送流量"
    nohup locust -f ./load_generator_boutique.py --headless > ./logs/sendFlow_boutique.log 2>&1 &
    wait
    echo "结束流量"
done

