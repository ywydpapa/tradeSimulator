from PIL import Image

# 이미지 열기
img = Image.open('mtPond.png').convert("RGBA")
datas = img.getdata()

newData = []
for item in datas:
    # 완전한 흰색(RGB 255,255,255)이면 투명으로
    if item[0] > 250 and item[1] > 250 and item[2] > 250:
        newData.append((255, 255, 255, 0))  # 투명
    else:
        newData.append(item)

img.putdata(newData)
img.save("output.png", "PNG")