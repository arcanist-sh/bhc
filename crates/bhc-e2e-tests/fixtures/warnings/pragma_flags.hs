{-# OPTIONS_GHC -Wall -fno-warn-incomplete-patterns #-}
-- Warning flags from the module's OPTIONS_GHC pragma: -Wall turns on the
-- missing-signatures warning, and -fno-warn-incomplete-patterns turns the
-- incomplete match off, whatever the command line says before them.
pair a b = (a, b)

isTrue :: Bool -> Int
isTrue True = 1

main :: IO ()
main = print (pair (isTrue True) ())
