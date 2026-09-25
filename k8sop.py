import kubernetes as k8s
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

class K8sOp:
    def __init__(self):
        # 1. 加载 kubeconfig（必须）
        k8s.config.load_kube_config(config_file="~/.kube/config")
        
        # 2. 修改默认配置，跳过 TLS 验证
        configuration = k8s.client.Configuration.get_default_copy()
        configuration.verify_ssl = False
        configuration.ssl_ca_cert = None
        k8s.client.Configuration.set_default(configuration)
        
        # 3. 创建 API 客户端
        self.k8sapi = k8s.client.CoreV1Api()
        self.k8sexapi = k8s.client.AppsV1Api()   # 用于 Deployment 等

    def get_deployment_instance(self, svc_name, namespace):
        k8sres = self.k8sexapi.list_namespaced_deployment(namespace)
        rt = None
        for r in k8sres.items:
            if r.metadata.name == svc_name:
                rt = r
                break
        return rt

    def scale_deployment_by_instance(self, deploy_instance, replicas):
        deploy_instance.spec.replicas = replicas
        k8sres = self.k8sexapi.patch_namespaced_deployment(
            deploy_instance.metadata.name,
            deploy_instance.metadata.namespace,
            deploy_instance
        )
        return k8sres

    def scale_deployment_by_replicas(self, svc_name, namespace, replicas):
        print(f"Getting deployment '{svc_name}' in namespace '{namespace}'")
        # k8sres = self.k8sexapi.list_namespaced_deployment(namespace)
        # rt = None
        # for r in k8sres.items:
        #     if r.metadata.name == svc_name:
        #         rt = r
        #         break
        # return rt
        ins = self.get_deployment_instance(svc_name, namespace)
        if ins is None:
            print("Error: No this deployment!!")
            return
        self.scale_deployment_by_instance(ins, replicas)
    
    def get_deployment_replicas(self, svc_name, namespace):
        # res = self.k8sexapi.read_namespaced_replica_set(svc_name, namespace)
        res = self.k8sexapi.read_namespaced_deployment_scale(svc_name, namespace)
        return res.spec.replicas
