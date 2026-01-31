import requests
import os
import sys

def test_api():
    print("Testing API...")
    try:
        # 1. Health Check
        resp = requests.get("http://localhost:8000/health", timeout=5)
        if resp.status_code == 200:
            print(f"✅ /health check PASSED: {resp.json()}")
        else:
            print(f"❌ /health check FAILED: {resp.status_code} - {resp.text}")
            return False

        # 2. Prediction Check
        # Find a random image in data/val
        img_path = None
        for root, _, files in os.walk("data/val"):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(root, f)
                    break
            if img_path: break
        
        if not img_path:
            print("⚠️ No image found for prediction test. Skipping.")
            return True

        print(f"Testing prediction with: {img_path}")
        with open(img_path, "rb") as f:
            files = {"file": f}
            resp = requests.post("http://localhost:8000/predict", files=files, timeout=10)
        
        if resp.status_code == 200:
            result = resp.json()
            print(f"✅ /predict PASSED: {result}")
            return True
        else:
            print(f"❌ /predict FAILED: {resp.status_code} - {resp.text}")
            return False

    except Exception as e:
        print(f"❌ API connection failed: {e}")
        return False

if __name__ == "__main__":
    success = test_api()
    if success:
        print("\n🏆 SYSTEM READY FOR SUBMISSION")
        sys.exit(0)
    else:
        print("\n⚠️ ISSUES DETECTED")
        sys.exit(1)
