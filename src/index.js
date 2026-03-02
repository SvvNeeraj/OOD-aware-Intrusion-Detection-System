const express = require('express');
const path = require("path");
const bcrypt = require("bcrypt");
const collection = require("./config");

// imported express and other modules


// create an express application
const app = express();

//convert data to json format
app.use(express.json());

app.use(express.urlencoded({extended:false}));

//use EJS as view engine
app.set('view engine','ejs');
//static file

app.use(express.static("public"));
app.use(express.static(path.join(__dirname, "..")));
const FLASK_INPUT_URL = process.env.FLASK_INPUT_URL || "http://127.0.0.1:5000/";
const FLASK_BATCH_URL = process.env.FLASK_BATCH_URL || "http://127.0.0.1:5000/batch";
const FLASK_EVAL_URL = process.env.FLASK_EVAL_URL || "http://127.0.0.1:5000/evaluation";

//first parameter is root and second is call back function
//in call back function we have two parameters 1.request and response
//rendering login page 
app.get("/",(req,res)=>{
    res.render("login");
});
//rendering signup page
app.get("/signup",(req,res)=>{
     res.render("signup");

});

//register user
app.post("/signup", async (req,res)=>{
    const data = {
        name:req.body.username,
        password:req.body.password
    }
    //check if user already exists
    const existingUser = await collection.findOne({name: data.name});
    if(existingUser){
        res.send("Username already exists");
    }else{
        //hash the password
        const saltRounds = 10;//number of salt round for bcrypt
        const hashedPassword = await bcrypt.hash(data.password, saltRounds);
      
        data.password = hashedPassword;//replacing hash password with original password

        const userdata = await collection.insertMany(data);
        console.log(userdata);
    }
});

//login user

app.post("/login",async (req,res)=>{
    try{
        const check = await collection.findOne({name:req.body.username});
        if(!check){
           res.send("Username not found");
        }
        //compare the hash password from the database with the plain test
        const isPasswordMatch = await bcrypt.compare(req.body.password , check.password);
        if(isPasswordMatch){
            res.render("home");
        }else{
            req.send("wrong password");
        }
    }
    catch{
           res.send("wrong details");
    }
});


app.get("/about", (req, res) => {
  res.sendFile(path.join(__dirname, "../about.html"));
});

app.get("/predict", (req, res) => {
  res.sendFile(path.join(__dirname, "../predict.html"));
});

app.get("/input", (req, res) => {
  res.render("input", {
    flaskInputUrl: FLASK_INPUT_URL,
    flaskBatchUrl: FLASK_BATCH_URL,
    flaskEvalUrl: FLASK_EVAL_URL,
  });
});

app.get("/batch", (req, res) => {
  res.redirect(FLASK_BATCH_URL);
});

app.get("/evaluation", (req, res) => {
  res.redirect(FLASK_EVAL_URL);
});


app.get("/", (req, res) => {
  res.send("Server is running fine 🚀");
});

//choose a port to run your application
const PORT = 5001;
app.listen(PORT, () => {
  console.log(`🚀 Server running at http://localhost:${PORT}`);
});

