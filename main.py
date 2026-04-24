from operator import invert

import cv2
import numpy as np


def find_edges(cut_img):

    gray = cv2.cvtColor(cut_img, cv2.COLOR_BGR2GRAY)
    _,binary = cv2.threshold(gray,110,255,cv2.THRESH_BINARY)
    inverted = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(2,2))
    closed = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel,iterations = 3)
    edegs = cv2.Canny(closed,50,150)


    return edegs


def Horiz_lines_detect(cut_img,edges,thresh,minlength,maxlength):

    Hlines = cv2.HoughLinesP(edges,1,theta=np.pi/180,threshold=thresh,minLineLength=minlength,maxLineGap=maxlength)

    horiz_lines = []

    if Hlines is not None:
        for line in Hlines:
            x1,y1,x2,y2 = line[0]
            angel = np.degrees(np.arctan2(y2-y1,x2-x1))

            if abs(angel)<5 or abs(angel)>175:
                horiz_lines.append([x1,y1,x2,y2])
                cv2.line(cut_img,(x1,y1),(x2,y2),(0,255,0),2)

    return horiz_lines,cut_img

def Vertical_lines_detect(cut_img,edges,thresh,minlength,maxlength):

    Vlines = cv2.HoughLinesP(edges,1,theta=np.pi/180,threshold=thresh,minLineLength=minlength,maxLineGap=maxlength)

    vertical_lines = []

    if Vlines is not None:
        for line in Vlines:
            x1,y1,x2,y2 = line[0]
            angel = np.degrees(np.arctan2(y2-y1,x2-x1))

            if abs(abs(angel)-90)<5:
                vertical_lines.append([x1,y1,x2,y2])
                cv2.line(cut_img,(x1,y1),(x2,y2),(255,255,0),2)

    return vertical_lines,cut_img

def get_intersection(line1,line2):
    x1,y1,x2,y2 = line1
    x3,y3,x4,y4 = line2

    dx1 = x1-x2
    dy1 = y1-y2
    dx2 = x3-x4
    dy2 = y3-y4

    cross = dx1*dy2 - dy1*dx2

    if abs(cross)<1e-6:
        return None

    t = ((x3-x1)*dy2-(y3-y1)*dx2)/cross

    x = x1+dx1*t
    y = y1+dy1*t

    return int(x),int(y)

def Is_slant(line1,line2):
    x1,y1,x2,y2 = line1
    x3,y3,x4,y4 = line2

    angel1 = np.degrees(np.arctan2(y2-y1,x2-x1))
    angel2 = np.degrees(np.arctan2(y3-y4,x3-x4))

    angel_diff = abs(angel1-angel2)
    angel_diff = min(angel_diff,360-angel_diff)
    angel_diff = min(angel_diff,abs(180-angel_diff))

    is_prep = abs(angel_diff-90) <5

    return is_prep,angel_diff

def find_edges_task3(cut_img):

    gray = cv2.cvtColor(cut_img,cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,3,2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(2,2))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    edges = cv2.Canny(closed,50,150)

    cv2.imshow('cut_img',cut_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return edges

def task1(img_path):
    img = cv2.imread(img_path)
    cut_img = img[100:300,250:-20]
    edges = find_edges(cut_img)
    Hlines, cut_img = Horiz_lines_detect(cut_img,edges,100,100,100)
    Vlines, cut_img = Vertical_lines_detect(cut_img,edges,50,20,20)
    # print(Hlines)
    # print(Vlines)

    inter = get_intersection(Hlines[0],Vlines[1])
    a_x = inter[0]+250
    a_y = inter[1]+100
    A = (a_x,a_y)
    print(f"A的坐标为：{A}")
    cv2.circle(img,(a_x,a_y),2,(0,0,0),10)

    cv2.imshow('cut_img',cut_img)
    cv2.imshow('img', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def task2(img_path):
    img = cv2.imread(img_path)
    cut_img = img[100:300,100:-20]
    edges = find_edges(cut_img)
    Hlines, cut_img = Horiz_lines_detect(cut_img,edges,100,100,100)
    Vlines, cut_img = Vertical_lines_detect(cut_img,edges,50,20,40)
    # print(Hlines)
    # print(Vlines)

    sort = sorted(Vlines,key=lambda x:x[0])
    # print(sort)

    res = []
    angels = []

    for i in range(len(sort)):
        r,a = Is_slant(sort[i],Hlines[0])
        res.append(r)
        angels.append(a)

    if res[0] == False or res[1] == False:
        print(f"AL极耳歪斜，歪斜角度为{abs((angels[0]+angels[1])/2-90)}")

    else:
        print(f"AL极耳未歪斜，角度为{abs((angels[0] + angels[1]) / 2 )}")

    if res[2] == False or res[3] == False:
        print(f"NI极耳歪斜，歪斜角度为{abs((angels[2] + angels[3]) / 2 - 90)}")

    else:
        print(f"NI极耳未歪斜，角度为{abs((angels[2] + angels[3]) / 2)}")


    cv2.imshow('cut_img',cut_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def task3(img_path):
    img = cv2.imread(img_path)
    cut_img = img[100:400,50:-400]
    edges1 = find_edges(cut_img)
    edges2 = find_edges_task3(cut_img)
    Hlines, cut_img = Horiz_lines_detect(cut_img,edges1,50,50,100)
    Vlines, cut_img = Vertical_lines_detect(cut_img,edges2,60,80,40)
    # print(Hlines)
    # print(Vlines)

    inter = get_intersection(Hlines[0],Vlines[-1])
    c_x = inter[0]+50
    c_y = inter[1]+100
    C = (c_x,c_y)
    print(f"C的坐标为：{C}")
    cv2.circle(img,(c_x,c_y),1,(0,0,0),10)

    cv2.imshow('cut_img',cut_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':

    img_path = './test_img.png'

    task1(img_path)
    task2(img_path)
    task3(img_path)
    print("success!!")