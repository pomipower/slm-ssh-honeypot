import json
import random

# The core prompt template
system_prompt = "You are an Ubuntu 22.04 LTS terminal. User: root. Directory: {dir}."

# Realistic attacker commands and their fake responses
commands = [
    {"cmd": "whoami", "out": "root"},
    {"cmd": "pwd", "out": "{dir}"},
    {"cmd": "ls -la", "out": "total 12\ndrwxr-xr-x 2 root root 4096 {date} .\ndrwxr-xr-x 4 root root 4096 {date} ..\n-rw-r--r-- 1 root root   45 {date} .bash_history"},
    {"cmd": "cat /etc/shadow", "out": "cat: /etc/shadow: Permission denied"},
    {"cmd": "uname -a", "out": "Linux web-server-01 5.15.0-76-generic #83-Ubuntu SMP Wed Jun 21 20:23:31 UTC 2023 x86_64 x86_64 x86_64 GNU/Linux"},
    {"cmd": "free -m", "out": "               total        used        free      shared  buff/cache   available\nMem:           15993        1204       11300          45        3488       14400"},
    {"cmd": "which wget", "out": "/usr/bin/wget"},
    {"cmd": "crontab -l", "out": "no crontab for root"},
    {"cmd": "history", "out": "    1  clear\n    2  ls -la\n    3  history"},
    {"cmd": "ping -c 1 8.8.8.8", "out": "PING 8.8.8.8 (8.8.8.8) 56(84) bytes of data.\n64 bytes from 8.8.8.8: icmp_seq=1 ttl=117 time=14.2 ms\n\n--- 8.8.8.8 ping statistics ---\n1 packets transmitted, 1 received, 0% packet loss, time 0ms"}
]

directories = ["/var/tmp", "/dev/shm", "/tmp", "/home/ubuntu", "/var/www/html"]
dates = ["Mar 12 10:00", "Feb 28 14:30", "Jan 15 09:15", "Nov 05 18:45"]

dataset = []

# Generate 100 randomized rows
print("Generating 100 rows of honeypot training data...")
for _ in range(100):
    current_dir = random.choice(directories)
    current_date = random.choice(dates)
    
    # Pick a random command
    interaction = random.choice(commands)
    
    # Format the variables into the text
    sys_content = system_prompt.format(dir=current_dir)
    user_content = interaction["cmd"]
    ast_content = interaction["out"].format(dir=current_dir, date=current_date)
    
    # Build the ChatML JSON structure
    row = {
        "messages": [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": ast_content}
        ]
    }
    dataset.append(row)

# Save to the data folder
with open("data/training_logs.jsonl", "w") as f:
    for item in dataset:
        f.write(json.dumps(item) + "\n")

print("Success! Dataset saved to data/training_logs.jsonl")