from locust import HttpUser, TaskSet, task, constant
from locust import LoadTestShape
import random
from random import randint, choice
import base64

class BookInfoUserTasks(TaskSet):
    def __init__(self, parent):
        super().__init__(parent)
        

    @task(1)
    def get_productpage(self):
        self.client.get("/productpage")
    
    @task(1)
    def get_details(self):
        id = randint(0, 10)
        self.client.get(f"/details/{id}")
        #self.client.get("/details")
        # 使用随机 ID 或固定 ID
        #id = randint(0, 10)  # 假设 ID 范围是 0 到 10
        #self.client.get(f"/details/{id}")


    @task(1)
    def get_reviews(self):
        # self.client.get("/reviews")
        id = randint(0, 10)  # 假设 ID 范围是 0 到 10
        self.client.get(f"/reviews/{id}")  # 使用带参数的请求
    
    @task(1)
    def get_ratings(self):
        # self.client.get("/ratings")
        id = randint(0, 10)  # 假设 ID 范围是 0 到 10
        self.client.get(f"/ratings/{id}")  # 使用带参数的请求

class WebsiteUser(HttpUser):
    def on_start(self):
        return super().on_start()

    def on_stop(self):
        return super().on_stop()
    # host = "http://localhost:30001"
    host = "http://203.0.113.10:30888"
    # http://203.0.113.10:30578
    wait_time = constant(1)
    tasks = [BookInfoUserTasks]
    # tasks = [SockShopUserTasks]
    
class StagesShape(LoadTestShape):
    def __init__(self):
        super().__init__()
        lines = []
        with open("./random-100max.req", 'r') as f:
        #with open("./boutique/pyboutique/sendflow/normalFlow.req", 'r') as f:
            lines = list(map(int, f.readlines()))
            lines = [x for i,x in enumerate(lines) if i%1==0]
            self.lines = ([1]*5+lines+[1]*5)
            #self.lines = lines
    
    def tick(self):
        run_time = self.get_run_time()
        # for i in range(1, 100):
        #     return (i,1)
        #while True:
        for _ in range(10):#
            for i, v in enumerate(self.lines):
                #if run_time < (i+1)*10:#internal 10s
                if run_time < (i+1)*5:#internal为5
                    tick_data = (v, 100)                
                    return tick_data
