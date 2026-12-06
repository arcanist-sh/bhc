-- showsPrec parenthesizes a derived infix constructor by its fixity and
-- the text's top-level operators; Map keys that are Sets or () compare by
-- content, through fromList and fromListWith alike.
import qualified Data.Map as M
import qualified Data.Set as S

data I = Int :+: I | Z deriving (Show, Eq, Ord)

infixr 5 :*:
data J = Int :*: J | E deriving (Show, Eq, Ord)

main :: IO ()
main = do
  putStrLn (showsPrec 11 ((-1) :+: (2 :+: Z)) "")
  putStrLn (showsPrec 11 (1 :+: Z) "!")
  putStrLn (showsPrec 6 (1 :*: E) "")
  putStrLn (showsPrec 5 (1 :*: E) "")
  print (Just ((-1) :+: Z), shows (2 :*: E) "")
  let sets = [S.fromList [True, False], S.empty, S.fromList [True], S.fromList [False, True]]
  print (M.toList (M.fromListWith (+) (zip sets [1 :: Int ..])))
  print (M.toList (M.fromListWith (+) (zip ([(), (), ()] :: [()]) [1 :: Int ..])))
  print (M.toList (M.fromList (zip ([(), ()] :: [()]) "ab")))
  print (M.toList (M.fromListWith (++) [(S.fromList "ab", "x"), (S.empty, "y"), (S.fromList "ba", "z")]))
