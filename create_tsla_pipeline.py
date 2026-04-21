import os
import shutil

def copy_and_replace(src_dir, dest_dir, old_word, new_word):
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)
    for item in os.listdir(src_dir):
        if item == '__pycache__': continue
        s = os.path.join(src_dir, item)
        d = os.path.join(dest_dir, item)
        if os.path.isdir(s):
            copy_and_replace(s, d, old_word, new_word)
        else:
            if s.endswith('.py'):
                with open(s, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                content = content.replace(old_word, new_word)
                
                # Also replace the import paths if we are in training_tsla
                if 'training_tsla' in dest_dir:
                    content = content.replace('from src.data.', 'from src.data_tsla.')
                    content = content.replace('import src.data.', 'import src.data_tsla.')
                    
                with open(d, 'w', encoding='utf-8') as f:
                    f.write(content)

if __name__ == '__main__':
    base_dir = r"c:\BE project"
    os.chdir(base_dir)
    print("Working from:", os.getcwd())
    
    copy_and_replace(os.path.join('src','data'), os.path.join('src','data_tsla'), 'AAPL', 'TSLA')
    copy_and_replace(os.path.join('src','training'), os.path.join('src','training_tsla'), 'AAPL', 'TSLA')
    print("Successfully cloned AAPL pipelines to TSLA!")
