SELECT COUNT(*) FROM votes as v, posts as p, badges as b, users as u WHERE p.Id = v.PostId AND u.Id = p.OwnerUserId AND u.Id = b.UserId AND p.FavoriteCount<=1 AND p.Score<=1 AND u.Reputation>=1;
