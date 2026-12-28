# RiftWatch

RiftWatch is a League of Legends match review tool. It helps you find the plays that changed a game and choose one thing to practice next.

## What you can do

- **Review a match.** See where your team's estimated win chance changed most, then jump to that moment on the replay map.
- **Track your progress.** Compare your farming, vision, and objective participation with players in the same role and rank. Follow your RiftScore across games and see why you earned tags like MVP or ACE.
- **Plan your next game.** Spot recurring mistakes, set a practice goal, and explore champion matchups and team compositions.

RiftWatch builds these reviews from Riot match timelines. The map estimates movement between recorded positions. Rank comparisons need enough similar games, and win probability estimates require a trained model.

## Run locally

You'll need Docker Compose and a [Riot API key](https://developer.riotgames.com/). From the repository root, copy `.env.example` to `.env` if you don't already have one. Set `RIOT_API_KEY` there. The optional AI coach also uses `ANTHROPIC_API_KEY`.

```sh
docker compose up -d --build web
```

Open [localhost:8000](http://localhost:8000) and search for your Riot ID (`Name#TAG`). Your first lookup downloads recent matches.

## Development

The site uses Python, FastAPI, PostgreSQL, and Jinja templates. See the [roadmap](ROADMAP.md) for current work and planned features.

---

RiftWatch isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
