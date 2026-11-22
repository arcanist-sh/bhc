{-# OPTIONS_GHC -Werror #-}
-- A module's -Werror makes GHC's warnings fatal: the incomplete match fails
-- the build.
isTrue :: Bool -> Int
isTrue True = 1

main :: IO ()
main = print (isTrue True)
