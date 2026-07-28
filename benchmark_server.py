import json
import os
import time
import urllib.request
import threading

URL = "http://localhost:8080/v1/chat/completions"
API_KEY = os.environ.get("LLAMA_API_KEY", "")
HEADERS = {
    "Content-Type": "application/json",
    **({"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}),
}
DATA = {
    "messages": [{"role": "user", "content": "Explain the significance of virtual memory in computer systems in a detailed paragraph."}],
    "max_tokens": 50
}

results = []

def send_request(thread_id):
    req_data = json.dumps(DATA).encode('utf-8')
    req = urllib.request.Request(URL, data=req_data, headers=HEADERS, method='POST')
    
    start_time = time.time()
    try:
        with urllib.request.urlopen(req) as response:
            res_body = response.read().decode('utf-8')
            end_time = time.time()
            res_json = json.loads(res_body)
            
            elapsed = end_time - start_time
            # Get timing stats from the server response timings
            timings = res_json.get("timings", {})
            prompt_tps = timings.get("prompt_per_second", 0)
            pred_tps = timings.get("predicted_per_second", 0)
            
            results.append({
                "thread_id": thread_id,
                "elapsed": elapsed,
                "prompt_tps": prompt_tps,
                "pred_tps": pred_tps,
                "success": True
            })
    except Exception as e:
        results.append({
            "thread_id": thread_id,
            "error": str(e),
            "success": False
        })

def run_concurrent_bench(num_threads):
    global results
    results = []
    threads = []
    
    print(f"Starting {num_threads} concurrent requests...")
    start_time = time.time()
    for i in range(num_threads):
        t = threading.Thread(target=send_request, args=(i,))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
    total_elapsed = time.time() - start_time
    
    successes = [r for r in results if r["success"]]
    if not successes:
        print("All requests failed!")
        return None
        
    avg_prompt_tps = sum(r["prompt_tps"] for r in successes) / len(successes)
    avg_pred_tps = sum(r["pred_tps"] for r in successes) / len(successes)
    print(f"Concurrency {num_threads} completed in {total_elapsed:.2f}s.")
    print(f"Average Prompt Processing Speed: {avg_prompt_tps:.2f} t/s")
    print(f"Average Token Generation Speed: {avg_pred_tps:.2f} t/s")
    return {
        "concurrency": num_threads,
        "elapsed": total_elapsed,
        "prompt_tps": avg_prompt_tps,
        "pred_tps": avg_pred_tps
    }

if __name__ == "__main__":
    run_concurrent_bench(2)
