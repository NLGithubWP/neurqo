SELECT COUNT(*) FROM postHistory as ph, posts as p, users as u WHERE p.OwnerUserId = u.Id AND ph.UserId = u.Id AND p.Score>=31 AND u.DownVotes=6 AND u.UpVotes>=0 AND u.UpVotes<=0;
