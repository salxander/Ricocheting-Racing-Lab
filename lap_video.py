"""Re-simulate and film the fastest completed lap for each driver in a comparison."""
import argparse
import csv
import json
import math
import subprocess
from ast import literal_eval
from pathlib import Path

import pygame
from camera import Camera
from line_driver import LineDriver
from race_comparison import attempt, reference
from ppo_driver import DriverEnv
from tracks.procedural import generate


def fastest(rows, name):
    options = []
    for i,row in enumerate(rows):
        if row["driver"] != name or row["crashed"] != "False":
            continue
        laps = literal_eval(row["lap_ticks"])
        for a,b in zip([0]+laps,laps):
            options.append((b-a,i,a,b))
    duration,i,a,b = min(options)
    return rows[i],a,b


def film(folder, rows, name, encoder, model=None):
    row,a,b = fastest(rows,name)
    seed = int(row["seed"])
    contact = row["recoverable"] == "True"
    layout = generate(seed)
    env = DriverEnv(layout,max_steps=layout.max_steps,recoverable_walls=contact)
    if model:
        from circuit_lab import PPO,actor
        driver = actor(PPO.load(model,device="cpu"))
    elif name == "Reference":
        driver = reference(layout)
    else:
        params = json.loads((folder/f"{seed}-{contact}.json").read_text())
        driver = LineDriver(layout,params)
    start = int(row["heading"]),int(row["lateral"])
    check,frames = attempt(env,driver,start,True)
    for field in ("lap_ticks","gates","impacts","contact_ticks","ticks"):
        if str(check[field])!=row[field]:
            raise ValueError(f"Replay diverged at {field}")
    screen = pygame.Surface((1280,720))
    view = screen.subsurface((0,0,900,720))
    camera = Camera.for_track(env.track,view.get_size())
    title = pygame.font.Font(None,52)
    label = pygame.font.Font(None,28)
    digits = pygame.font.Font(None,62)
    target = folder/(name.lower().replace(" ","-")+".mp4")
    args = [encoder,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s","1280x720","-r","60","-i","-","-c:v","libx264","-threads","3",
            "-preset","fast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    color = "#ffb965" if contact else "#65efcb"
    def text(value,y,font=label,tint="#b9cfce"):
        screen.blit(font.render(value,True,tint),(944,y))
    car = env.car
    trail = []
    marks = []
    with subprocess.Popen(args,stdin=subprocess.PIPE) as process:
        for tick in range(a,b+1):
            x,y,angle,hits = frames[tick]
            car.x,car.y,car.angle = x,y,angle
            car.next_checkpoint = -1
            trail.append((x,y))
            screen.fill("#0d2022")
            camera.draw(view,env.track,car,trail)
            if tick>a and hits>frames[tick-1][3]:
                marks.append((x,y))
            for point in marks:
                pygame.draw.circle(view,"#ffb965",camera.point(point),7,2)
            previous = frames[max(0,tick-1)]
            speed = math.hypot(x-previous[0],y-previous[1])*60
            text(f"CIRCUIT  {seed}    /    BEST LAP",62,label,color)
            text(name,105,title,"#ffffff")
            text("LAP TIME",215)
            text(f"{(tick-a)/60:.3f} s",245,digits,"#ffffff")
            text("GROUND SPEED",340)
            text(f"{speed:.0f} px/s",372,digits,"#ffffff")
            text("WALL CONTACTS THIS LAP",470)
            text(str(hits-frames[a][3]),505,digits,color)
            text(f"Recorded lap    {(b-a)/60:.3f} s",635)
            data = pygame.image.tobytes(screen,"RGB")
            process.stdin.write(data)
        for _ in range(59):
            process.stdin.write(data)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Encoder failed")
    env.close()
    print(target,seed,start,a,b,(b-a)/60,len(marks),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--encoder",default="ffmpeg")
    parser.add_argument("--ppo",nargs=2,type=Path)
    args = parser.parse_args()
    pygame.font.init()
    with (args.folder/"runs.csv").open() as file:
        rows = list(csv.DictReader(file))
    if args.ppo:
        for name,path in zip(("Clean PPO","Contact PPO"),args.ppo):
            film(args.folder,rows,name,args.encoder,path)
    else:
        for name in ("Reference","Clean","Contact"):
            film(args.folder,rows,name,args.encoder)
