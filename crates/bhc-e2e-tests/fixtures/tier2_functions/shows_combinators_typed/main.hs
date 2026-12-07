-- The ShowS combinators' results are Strings wherever they are used:
-- printed, in a tuple, a list or a Maybe.
main :: IO ()
main = do
  print (showParen True (shows (4 :: Int)) "")
  print (showParen False (showsPrec 11 (4 :: Int)) "")
  print (shows (3 :: Int) "!", showString "x" "y")
  print [showParen True (shows (4 :: Int)) ""]
  print (Just (showParen True (shows True) ""))
  print (showString "x" (shows (4 :: Int) ""))
  print (showChar 'c' "d", True)
  print (showParen True (showString "a" . shows (4 :: Int)) "")
  print ((showChar 'q' . showString "rs") "t")
  print (map (\c -> showChar c "") "ab")
