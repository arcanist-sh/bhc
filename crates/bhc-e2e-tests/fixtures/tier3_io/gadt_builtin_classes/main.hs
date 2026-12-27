{-# LANGUAGE GADTs, ExistentialQuantification #-}
module Main where
data Q = forall a. (Eq a, Show a) => Q a a
f :: Q -> String
f (Q a b) = show (a == b)
g :: Q -> String
g (Q a b) = show (a == b) ++ show a
h :: Q -> String
h (Q a b) = show a ++ show (a == b, [a])
main :: IO ()
main = mapM_ putStrLn [f (Q 'a' 'a'), g (Q 'a' 'a'), h (Q 'a' 'b')]
