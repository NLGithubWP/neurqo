SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND u.CreationDate<='2014-03-09 16:11:38'::timestamp AND u.UpVotes>=0;
