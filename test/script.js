const canvas = document.getElementById("gameCanvas");
const ctx = canvas.getContext("2d");
const scoreEl = document.getElementById("score");

const grid = 24;
const tile = canvas.width / grid;

let snake;
let direction;
let nextDirection;
let food;
let score;
let timer;
let gameOver;

function randomCell() {
  return Math.floor(Math.random() * grid);
}

function spawnFood() {
  let next;
  do {
    next = { x: randomCell(), y: randomCell() };
  } while (snake.some((s) => s.x === next.x && s.y === next.y));
  return next;
}

function resetGame() {
  snake = [{ x: 12, y: 12 }];
  direction = { x: 1, y: 0 };
  nextDirection = { x: 1, y: 0 };
  food = spawnFood();
  score = 0;
  gameOver = false;
  scoreEl.textContent = String(score);

  clearInterval(timer);
  timer = setInterval(tick, 120);
  draw();
}

function endGame() {
  gameOver = true;
  clearInterval(timer);
  draw();
}

function tick() {
  if (gameOver) return;

  direction = nextDirection;
  const head = {
    x: snake[0].x + direction.x,
    y: snake[0].y + direction.y,
  };

  const hitWall = head.x < 0 || head.y < 0 || head.x >= grid || head.y >= grid;
  const hitSelf = snake.some((part) => part.x === head.x && part.y === head.y);
  if (hitWall || hitSelf) {
    endGame();
    return;
  }

  snake.unshift(head);

  if (head.x === food.x && head.y === food.y) {
    score += 1;
    scoreEl.textContent = String(score);
    food = spawnFood();
  } else {
    snake.pop();
  }

  draw();
}

function drawCell(x, y, color) {
  ctx.fillStyle = color;
  ctx.fillRect(x * tile, y * tile, tile - 1, tile - 1);
}

function drawGrid() {
  ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  ctx.lineWidth = 1;
  for (let i = 1; i < grid; i += 1) {
    const p = i * tile;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, canvas.height);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(canvas.width, p);
    ctx.stroke();
  }
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawGrid();

  drawCell(food.x, food.y, "#ff5d73");

  snake.forEach((part, idx) => {
    drawCell(part.x, part.y, idx === 0 ? "#8fff70" : "#53e08e");
  });

  if (gameOver) {
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = "bold 34px Segoe UI";
    ctx.fillText("Game Over", canvas.width / 2, canvas.height / 2 - 12);

    ctx.font = "20px Segoe UI";
    ctx.fillText(`Score: ${score}`, canvas.width / 2, canvas.height / 2 + 24);

    ctx.font = "16px Segoe UI";
    ctx.fillText("Press Space to restart", canvas.width / 2, canvas.height / 2 + 58);
  }
}

window.addEventListener("keydown", (e) => {
  const key = e.key.toLowerCase();

  if (gameOver && key === " ") {
    resetGame();
    return;
  }

  if ((key === "arrowup" || key === "w") && direction.y !== 1) {
    nextDirection = { x: 0, y: -1 };
  } else if ((key === "arrowdown" || key === "s") && direction.y !== -1) {
    nextDirection = { x: 0, y: 1 };
  } else if ((key === "arrowleft" || key === "a") && direction.x !== 1) {
    nextDirection = { x: -1, y: 0 };
  } else if ((key === "arrowright" || key === "d") && direction.x !== -1) {
    nextDirection = { x: 1, y: 0 };
  }
});

resetGame();
