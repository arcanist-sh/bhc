-- An exception raised while a string is being printed or measured ends the
-- program with the message and exit code 1, instead of a crash.
module Main where

data D = E | T Int D

which :: D -> String
which (T _ _) = "T"
which E = "E"

main :: IO ()
main = do
  putStrLn "before"
  putStrLn (which (error "boom") ++ "y")
  putStrLn "not reached"
