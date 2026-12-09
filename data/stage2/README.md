# Stage-2 photos

40 openly licensed photos from Wikimedia Commons, 8 per category (car, bike, house, flower, animal), cropped to a centred square and resized to 512 x 512 px. Licenses and authors are in [ATTRIBUTION.md](ATTRIBUTION.md); `contact_sheet.jpg` shows all 40.

- `images/`: the photos the agents see.
- `metadata.json`: what `emergent/tasks/photos.py` reads (category, labels, caption, source).
- `selection.json`: which Commons candidates were picked, with the labels; rebuild with `scripts/stage2_photos.py build`.

How they were chosen: `scripts/stage2_photos.py candidates` searched Commons *Quality images* whose title names the subject (cars: car, automobile; bikes: bicycle; houses: cottage, farmhouse, villa, bungalow; flowers: flower; animals: dog, cat, horse, cow, bird, deer), kept JPEGs of at least 800 px under CC0, public domain, CC BY or CC BY-SA, and 8 per category were picked by eye for a clear main subject and variety (colour, setting, era, number of objects).

## Labels (to check)

The categories, captions and labels are proposals, not yet verified (`"checked": false`). They are used **only to analyse errors** (for example whether a reconstruction lands in the right category); the agents never see them. To confirm one, fix it in `selection.json` if needed, set `"checked": true`, and rebuild (or edit `metadata.json` the same way).

| Image | Category | Caption | Labels |
|---|---|---|---|
| `car_01` | car | 1950s yellow sedan with white roof, parked on a road with autumn trees | colour: yellow, era: classic, setting: outdoor |
| `car_02` | car | blue vintage racing car with a horseshoe grille on a display stand in a dark showroom | colour: blue, era: vintage, setting: indoor |
| `car_03` | car | grey 1930s saloon car with round headlights on a gravel road | colour: grey, era: vintage, setting: outdoor |
| `car_04` | car | burnt-out wrecked hatchback with red-and-white tape in a frosty forest | colour: rust, era: modern, setting: outdoor |
| `car_05` | car | champagne BMW convertible, front three-quarter view, in front of a white wall | colour: beige, era: modern, setting: indoor |
| `car_06` | car | white Peugeot crossover on a dark floor with a red stripe at a car show | colour: white, era: modern, setting: indoor |
| `car_07` | car | silver 1940s streamlined coupe on a red carpet | colour: silver, era: vintage, setting: indoor |
| `car_08` | car | blue 1980s sedan seen from behind with its trunk open and full of sacks | colour: blue, era: 1980s, setting: outdoor |
| `bike_01` | bike | silhouette of a man standing with a bicycle against a sunset sky | colour: dark, setting: outdoor, people: yes |
| `bike_02` | bike | black and red electric bicycle on a shiny white floor in a showroom | colour: black/red, setting: indoor, people: no |
| `bike_03` | bike | cream step-through electric bicycle on a white platform at a trade show | colour: cream, setting: indoor, people: no |
| `bike_04` | bike | rusty orange bicycle sculpture with a basket in long grass | colour: orange, setting: outdoor, people: no |
| `bike_05` | bike | black mountain bike with yellow details leaning on a low wall by a beach | colour: black/yellow, setting: outdoor, people: no |
| `bike_06` | bike | bike polo players with mallets on an asphalt court, an old airliner behind | colour: mixed, setting: outdoor, people: yes |
| `bike_07` | bike | blue shared bicycle with a basket and a grey e-scooter on a waterfront path | colour: blue, setting: outdoor, people: no |
| `bike_08` | bike | black-and-white photo of a woman cycling, framed by a round tunnel opening | colour: black-and-white, setting: outdoor, people: yes |
| `house_01` | house | stone cottage with red doors and window frames, an old green pickup truck parked in front | material: stone, storeys: two, setting: rural |
| `house_02` | house | low thatched stone cottage with a red door and a stone wall | material: stone, storeys: one, setting: rural |
| `house_03` | house | grey two-storey farmhouse with a long front porch and brick chimneys | material: wood, storeys: two, setting: rural |
| `house_04` | house | black-and-white timber cottage with a lavender bush beside a road | material: timber/brick, storeys: two, setting: village |
| `house_05` | house | white cottage with a brown tiled roof, two chimneys and a front garden | material: render, storeys: two, setting: village |
| `house_06` | house | red-brick house behind a stone wall with a white wooden gate | material: brick, storeys: two, setting: village |
| `house_07` | house | cream neoclassical villa with balconies behind tall green hedges | material: stone, storeys: three, setting: town |
| `house_08` | house | row of brown Thai-style wooden bungalows with steep pointed roofs on gravel | material: wood, storeys: one, setting: resort |
| `flower_01` | flower | red desert rose flower close-up, blurred background | colour: red, count: one, view: close-up |
| `flower_02` | flower | deep blue star-shaped borage-like flowers close-up | colour: blue, count: few, view: close-up |
| `flower_03` | flower | pale blue and yellow water lily with a honeybee on it, dark background | colour: blue/yellow, count: one, view: close-up |
| `flower_04` | flower | field of red poppies with mountains and a hazy sky behind | colour: red, count: many, view: landscape |
| `flower_05` | flower | bunch of pink roses inside a yellow Michelin tyre | colour: pink, count: many, view: close-up |
| `flower_06` | flower | orange-red lily with water drops, green background | colour: orange-red, count: one, view: close-up |
| `flower_07` | flower | white daisy with yellow centre, dark background | colour: white/yellow, count: one, view: close-up |
| `flower_08` | flower | spotted orange tiger lily against a blue sky | colour: orange, count: one, view: close-up |
| `animal_01` | animal | black Labrador with a green collar looking up, side view | species: dog, colour: black, setting: plain background |
| `animal_02` | animal | small fluffy white dog with tongue out sitting on a wooden deck | species: dog, colour: white, setting: outdoor |
| `animal_03` | animal | calico cat lying on a stone step by a wooden door | species: cat, colour: calico, setting: outdoor |
| `animal_04` | animal | hairless Sphynx kitten with blue eyes on a white fluffy rug | species: cat, colour: pink, setting: indoor |
| `animal_05` | animal | white horse standing on a ridge with blue mountains and sky behind | species: horse, colour: white, setting: outdoor |
| `animal_06` | animal | shaggy ginger Highland cow with long horns on green grass | species: cow, colour: ginger, setting: outdoor |
| `animal_07` | animal | cattle egret with orange breeding plumage among green shrubs | species: bird, colour: white/orange, setting: outdoor |
| `animal_08` | animal | mule deer buck with antlers walking through grass by pine trees | species: deer, colour: brown, setting: outdoor |
