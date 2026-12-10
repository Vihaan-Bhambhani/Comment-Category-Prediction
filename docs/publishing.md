# Publishing to GitHub

The intended repository name is:

`Vihaan-Bhambhani/Comment-Category-Prediction`

The repository does not exist yet. Create an empty **public** repository at:

https://github.com/new

Use the name `Comment-Category-Prediction`. Do not initialize it with a README, `.gitignore`, or license because those files are already included here.

Then, from the extracted project directory:

```bash
git init -b main
git add .
git commit -m "Add audited comment category prediction project"
git remote add origin https://github.com/Vihaan-Bhambhani/Comment-Category-Prediction.git
git push -u origin main
```

Do not add the competition CSVs. The `.gitignore` excludes local data and generated model outputs.

After the empty repository is created, the connected GitHub integration can also populate the repository contents; repository creation itself is not exposed by the GitHub actions available in this session.
