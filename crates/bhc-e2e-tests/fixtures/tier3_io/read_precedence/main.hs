-- Read with precedence (BHC-BRIEF-0006): hand-written readsPrec instances
-- built from readParen, lex and readsPrec 11 (splitmix/colour shape); read,
-- reads and readsPrec route through them; lex follows Haskell 2010.
data G = G Int Int deriving Show
instance Read G where
  readsPrec d r = readParen (d > 10) (\r0 ->
    [ (G a b, r3)
    | ("G", r1) <- lex r0
    , (a, r2) <- readsPrec 11 r1
    , (b, r3) <- readsPrec 11 r2
    ]) r

data P = P Double deriving Show
instance Read P where
  readsPrec d r = readParen (d > 10) (\r0 -> [(P x, t) | ("mkP", s) <- lex r0, (x, t) <- readsPrec 11 s]) r

data C = Red | Blue deriving (Show, Read)

main :: IO ()
main = do
  print (lex "  SMGen 1 2")
  print (lex "(-3)")
  print (lex "")
  print (readsPrec 0 "G 1 2 rest" :: [(G, String)])
  print (readsPrec 11 "(G 3 (-4))" :: [(G, String)])
  print (readsPrec 11 "G 3 4" :: [(G, String)])
  print (reads "mkP 2.5" :: [(P, String)])
  print (readsPrec 0 "Blue x" :: [(C, String)])
  print (readsPrec 0 " 42 tail" :: [(Int, String)])
  print (readParen True (\s -> [(1 :: Int, s)]) "( ) z")
  print (read "G 5 6" :: G)
